using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace Sandbrain;

/// <summary>The graphics card in a PC, by way of Vulkan 1.3, which comes with its driver. Nothing has to be installed. Only one thread at a time can use it.</summary>
sealed unsafe class Vulkan : Gpu
{
	// There's only one instance, for as long as the program runs. Without any, drivers are unloaded, and after a few times Nvidia's doesn't come back
	static delegate* unmanaged<nint, nint, nint> find;
	static nint instance;
	readonly Dictionary<string, nint> found = new();
	readonly nint card, device, queue, pool, layout;
	readonly int[] kinds;
	readonly bool tensor;


	// --- Calling it. Everything it takes is a whole number or somewhere in memory, so one way of calling does for all of it ---

	nint Function( string name )
	{
		if ( found.TryGetValue( name, out var f ) ) return f;
		return found[name] = (f = find( instance, Text( name ) )) != 0 ? f : throw new PlatformNotSupportedException( $"This graphics driver is too old. It has no {name}" );
	}
	int Tell( string name, params ReadOnlySpan<nint> with )
	{
		var w = stackalloc nint[6];
		with.CopyTo( new( w, 6 ) );
		return ((delegate* unmanaged<nint, nint, nint, nint, nint, nint, int>)Function( name ))( w[0], w[1], w[2], w[3], w[4], w[5] );
	}

	/// <summary>The same for something that can go wrong, and says so.</summary>
	void Do( string name, params ReadOnlySpan<nint> with )
	{
		var said = Tell( name, with );
		if ( said == -9 ) throw new PlatformNotSupportedException( "There's no driver for a graphics card here" );
		if ( said < 0 ) throw new InvalidOperationException( $"The graphics card can't go on: {name} said {said}" );
	}
	nint Make( string name, nint on, nint how )
	{
		nint made = 0;
		Do( name, on, how, 0, (nint)(&made) );
		return made;
	}

	// Something to pass it, one field after another, lined up the way C would. The first is always the number of the structure it is. Vulkan has
	// no use for any of it once it's been called, so it goes round and round in the same place
	const int Scratch = 1 << 20;
	readonly nint scratch = (nint)NativeMemory.Alloc( Scratch );
	int used;
	nint Room( int bytes )
	{
		if ( used + bytes > Scratch ) used = 0;
		var at = scratch + used;
		new Span<byte>( (void*)at, bytes ).Clear();
		used += (bytes + 15) / 16 * 16;
		return at;
	}
	nint Text( string s )
	{
		var to = Room( s.Length + 1 );
		for ( var i = 0; i < s.Length; i++ ) ((byte*)to)[i] = (byte)s[i];
		return to;
	}
	nint Of( params object[] fields )
	{
		var (at, all) = (0, Room( fields.Length * 8 ));
		foreach ( var f in fields )
		{
			var size = f is int or float ? 4 : 8;
			at = (at + size - 1) / size * size;
			if ( size == 4 ) *(int*)(all + at) = f is int i ? i : BitConverter.SingleToInt32Bits( (float)f );
			else *(long*)(all + at) = f is nint n ? n : (long)f;
			at += size;
		}
		return all;
	}

	public Vulkan()
	{
		nint made = 0;
		if ( instance == 0 )
		{
			if ( !NativeLibrary.TryLoad( "libvulkan.so.1", out var driver ) && !NativeLibrary.TryLoad( "vulkan-1.dll", out driver ) ) throw new PlatformNotSupportedException( "There's no Vulkan here, so there may be no graphics card, or no driver for it" );
			find = (delegate* unmanaged<nint, nint, nint>)NativeLibrary.GetExport( driver, "vkGetInstanceProcAddr" );
			Do( "vkCreateInstance", Of( 1, 0L, 0, Of( 0, 0L, 0L, 0, 0L, 0, 1 << 22 | 3 << 12 ), 0, 0L, 0, 0L ), 0, (nint)(&made) );
			instance = made;
		}

		// A card of its own if there is one, or else what's in the processor. Some computers also have one that's only pretending, which is no use
		var n = 16;
		var cards = (nint*)Room( 128 );
		var about = Room( 4096 );
		Do( "vkEnumeratePhysicalDevices", instance, (nint)(&n), (nint)cards );
		int Sort( nint c )
		{
			Tell( "vkGetPhysicalDeviceProperties", c, about );
			return ((int*)about)[4] switch { 2 => 0, 1 => 1, 3 => 2, _ => 3 };
		}
		card = new Span<nint>( cards, n ).ToArray().Where( c => Sort( c ) < 3 ).OrderBy( Sort ).FirstOrDefault();
		if ( card == 0 ) throw new PlatformNotSupportedException( "There's no graphics card here" );
		Sort( card );
		Name = Marshal.PtrToStringUTF8( about + 20 );

		// Only Nvidia's tensor cores, from the RTX 20 series on, take tiles of any size so far
		Do( "vkEnumerateDeviceExtensionProperties", card, 0, (nint)(&n) );
		var names = Room( n * 260 );
		Do( "vkEnumerateDeviceExtensionProperties", card, 0, (nint)(&n), names );
		var has = Enumerable.Range( 0, n ).Select( i => Marshal.PtrToStringUTF8( names + i * 260 ) ).ToHashSet();
		var extras = new[] { "VK_KHR_cooperative_matrix", "VK_NV_cooperative_matrix2" };
		if ( !(tensor = extras.All( has.Contains ) && Environment.GetEnvironmentVariable( "SANDBRAIN_PLAIN" ) != "1") ) extras = [];

		// Turn on everything it can do, apart from checking every read, which is slow. That's Vulkan 1.1, 1.2 and 1.3, tensor cores, and the rest
		nint can = 0;
		foreach ( var type in tensor ? new[] { 49, 51, 53, 1000506000, 1000593000, 1000059000 } : [49, 51, 53, 1000059000] )
		{
			var next = Room( 512 );
			(*(int*)next, ((nint*)next)[1], can) = (type, can, next);
		}
		Tell( "vkGetPhysicalDeviceFeatures2", card, can );
		((int*)can)[4] = 0;

		// Somewhere for the work to go. A queue that's only for sums doesn't have to share with whatever's on the screen
		n = 16;
		var families = (int*)Room( 16 * 24 );
		Tell( "vkGetPhysicalDeviceQueueFamilyProperties", card, (nint)(&n), (nint)families );
		var family = Enumerable.Range( 0, n ).Where( i => (families[i * 6] & 2) != 0 ).OrderBy( i => families[i * 6] & 1 ).First();
		device = Make( "vkCreateDevice", card, Of( 3, can, 0, 1, Of( 2, 0L, 0, family, 1, Of( 1f ) ), 0, 0L, extras.Length, Of( extras.Select( w => (object)Text( w ) ).ToArray() ), 0L ) );
		Tell( "vkGetDeviceQueue", device, family, 0, (nint)(&made) );
		queue = made;
		pool = Make( "vkCreateCommandPool", device, Of( 39, 0L, 0, family ) );
		layout = Make( "vkCreatePipelineLayout", device, Of( 30, 0L, 0, 0, 0L, 1, Of( 32, 0, 128 ) ) );
		var memory = (int*)Room( 1024 );
		Tell( "vkGetPhysicalDeviceMemoryProperties", card, (nint)memory );
		kinds = Enumerable.Range( 0, memory[0] ).Select( i => memory[1 + i * 2] ).ToArray();
		AppDomain.CurrentDomain.ProcessExit += AtTheEnd;
	}

	/// <summary>Drivers have threads of their own, which can bring the program down if it finishes while they're still busy with something.</summary>
	void AtTheEnd( object sender, EventArgs e ) => Dispose();
	public override bool Multiplies( string t ) => tensor && t == "f16";

	int closed;
	public override void Dispose()
	{
		if ( System.Threading.Interlocked.Exchange( ref closed, 1 ) != 0 ) return;
		AppDomain.CurrentDomain.ProcessExit -= AtTheEnd;
		Wait();
		foreach ( var p in compiled ) Tell( "vkDestroyPipeline", device, p );
		compiled.Clear();
		ClearPrograms();
		foreach ( var m in memories.ToArray() ) Free( m );
		Tell( "vkDestroyPipelineLayout", device, layout );
		Tell( "vkDestroyCommandPool", device, pool );
		Tell( "vkDestroyDevice", device );
		NativeMemory.Free( (void*)scratch );
	}

	// --- Memory ---

	readonly HashSet<Memory> memories = new();

	/// <param name="wants">What sort of memory, best first. 1 is on the card, 2 can be seen from here, 4 without having to say so, and 8 is quick to read from here.</param>
	Memory New( long bytes, params int[] wants )
	{
		bytes = Math.Max( 1, (bytes + Block - 1) / Block ) * Block;
		var buffer = Make( "vkCreateBuffer", device, Of( 12, 0L, 0, bytes, 0x20022, 0, 0, 0L ) );
		var needs = stackalloc long[3];
		Tell( "vkGetBufferMemoryRequirements", device, buffer, (nint)needs );
		var may = needs[2];

		// If there's no room for the best sort, the next will have to do
		nint memory = 0;
		foreach ( var kind in wants.Select( w => Array.FindIndex( kinds, k => (k & w) == w ) ).Where( k => k >= 0 && (may >> k & 1) != 0 ) )
			if ( Tell( "vkAllocateMemory", device, Of( 5, Of( 1000060000, 0L, 2, 0 ), needs[0], kind ), 0, (nint)(&memory) ) >= 0 ) break;
		if ( memory == 0 )
		{
			Tell( "vkDestroyBuffer", device, buffer );
			throw Full( bytes );
		}
		Do( "vkBindBufferMemory", device, buffer, memory );
		nint at = 0;
		if ( wants[0] > 1 ) Do( "vkMapMemory", device, memory, 0, -1, 0, (nint)(&at) );
		var made = new Memory( ((delegate* unmanaged<nint, nint, ulong>)Function( "vkGetBufferDeviceAddress" ))( device, Of( 1000244001, 0L, buffer ) ), at, bytes, buffer, memory );
		memories.Add( made );
		return made;
	}
	public override Memory Card( long bytes )
	{
		var made = New( bytes, 1 );
		var list = new Lines( this );
		Tell( "vkCmdFillBuffer", list.Handle, made.Buffer, 0, -1, 0 );
		list.Start();
		return made;
	}
	public override Memory There( long bytes ) => New( bytes, 7, 6 );
	public override Memory Back( long bytes ) => New( bytes, 14, 6 );
	public override void Free( Memory m )
	{
		Wait();
		if ( !memories.Remove( m ) ) return;
		Tell( "vkDestroyBuffer", device, m.Buffer );
		Tell( "vkFreeMemory", device, m.Kept );
	}

	// --- Programs ---

	readonly List<nint> compiled = new();
	protected override Kernel Write( int gives, int together ) => new Spirv( gives, together );
	protected override nint Compile( Kernel k )
	{
		var words = ((Spirv)k).Words();
		// The workgroup shape and argument layout are already encoded in the SPIR-V.
		var bytes = MemoryMarshal.AsBytes( words.AsSpan() );
		var known = AlreadyCompiled( bytes, 0, k.Exactly, out var key );
		if ( known != 0 ) return known;
		fixed ( uint* w = words )
		{
			var module = Make( "vkCreateShaderModule", device, Of( 16, 0L, 0, words.Length * 4L, (nint)w ) );
			nint made = 0;
			try
			{
				Do( "vkCreateComputePipelines", device, 0, 1, Of( 29, 0L, 0, 18L, 0L, 0, 32, module, Text( "main" ), 0L, layout, 0L, 0, 0 ), 0, (nint)(&made) );
			}
			finally { Tell( "vkDestroyShaderModule", device, module ); }
			RecordProgram( key, bytes, made );
			compiled.Add( made );
			return made;
		}
	}

	// --- Lists of things to do ---

	sealed class Lines : List
	{
		readonly Vulkan on;
		public readonly nint Handle;

		public Lines( Vulkan on )
		{
			this.on = on;
			nint list = 0;
			on.Do( "vkAllocateCommandBuffers", on.device, on.Of( 40, 0L, on.pool, 0, 1 ), (nint)(&list) );
			on.Do( "vkBeginCommandBuffer", Handle = list, on.Of( 42, 0L, 1, 0L ) );
			Wait();
		}
		public override List Run( nint program, (int X, int Y, int Z) groups, params ReadOnlySpan<ulong> with )
		{
			on.Tell( "vkCmdBindPipeline", Handle, 1, program );
			fixed ( ulong* w = with ) on.Tell( "vkCmdPushConstants", Handle, on.layout, 32, 0, with.Length * 8, (nint)w );
			on.Tell( "vkCmdDispatch", Handle, groups.X, groups.Y, groups.Z );
			return this;
		}

		/// <summary>Whatever's been written so far has to be there before anything else goes on, whoever wrote it and whoever's going to read it.</summary>
		public override List Wait()
		{
			const long Everybody = 0x14000, Written = 0x10000, Used = 0x18000;
			on.Tell( "vkCmdPipelineBarrier2", Handle, on.Of( 1000314003, 0L, 0, 1, on.Of( 1000314000, 0L, Everybody, Written, Everybody, Used ), 0, 0L, 0, 0L ) );
			return this;
		}
		public override void Start()
		{
			Wait();
			on.Do( "vkEndCommandBuffer", Handle );
			on.Wait();
			on.Do( "vkQueueSubmit2", on.queue, 1, on.Of( 1000314004, 0L, 0, 0, 0L, 1, on.Of( 1000314006, 0L, Handle, 0 ), 0, 0L ) );
			on.going = Handle;
		}
	}
	public override List New() => new Lines( this );
	protected override void Finish( nint list )
	{
		Do( "vkQueueWaitIdle", queue );
		Tell( "vkFreeCommandBuffers", device, pool, 1, (nint)(&list) );
	}
}
