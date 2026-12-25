using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Sandbrain;

/// <summary>The graphics chip in a Mac, by way of Metal 4, which comes with macOS 26 and later. It shares its memory with everything else, so nothing has to be sent.</summary>
sealed unsafe class Metal : Gpu
{
	const string ObjC = "/usr/lib/libobjc.dylib";
	[DllImport( "/System/Library/Frameworks/Metal.framework/Metal" )] static extern nint MTLCreateSystemDefaultDevice();
	[DllImport( ObjC )] static extern nint objc_getClass( string name );
	[DllImport( ObjC )] static extern nint sel_registerName( string name );
	[DllImport( ObjC )] static extern nint objc_autoreleasePoolPush();
	[DllImport( ObjC )] static extern void objc_autoreleasePoolPop( nint pool );
	[DllImport( ObjC, EntryPoint = "objc_msgSend" )] static extern nint Send( nint to, nint what, nint a = 0, nint b = 0, nint c = 0 );
	[DllImport( ObjC, EntryPoint = "objc_msgSend" )] static extern void Send( nint to, nint what, Size groups, Size each );
	record struct Size( long X, long Y, long Z );

	static readonly Dictionary<string, nint> selectors = new();
	static nint Named( string name ) => selectors.TryGetValue( name, out var s ) ? s : selectors[name] = sel_registerName( name );
	static nint Tell( nint to, string what, nint a = 0, nint b = 0, nint c = 0 ) => Send( to, Named( what ), a, b, c );
	static nint Text( string s )
	{
		var bytes = Marshal.StringToCoTaskMemUTF8( s );
		var text = Tell( objc_getClass( "NSString" ), "stringWithUTF8String:", bytes );
		Marshal.FreeCoTaskMem( bytes );
		return text;
	}
	static string Said( nint wrong ) => Marshal.PtrToStringUTF8( Tell( Tell( wrong, "localizedDescription" ), "UTF8String" ) );

	readonly nint device, queue, near;
	readonly Dictionary<nint, int> together = new();

	/// <summary>The list that's being done, if there is one.</summary>
	nint going;

	public Metal()
	{
		if ( !OperatingSystem.IsMacOSVersionAtLeast( 26 ) || (device = MTLCreateSystemDefaultDevice()) == 0 ) throw new PlatformNotSupportedException( "It takes a Mac with macOS 26 or later" );
		(Name, queue) = (Marshal.PtrToStringUTF8( Tell( Tell( device, "name" ), "UTF8String" ) ), Tell( device, "newCommandQueue" ));

		// Programs go by where things are in memory, so it has to be told to have all of it at hand
		var how = Tell( Tell( objc_getClass( "MTLResidencySetDescriptor" ), "alloc" ), "init" );
		near = Tell( device, "newResidencySetWithDescriptor:error:", how );
		Tell( how, "release" );
		Tell( queue, "addResidencySet:", near );
	}
	public override bool Multiplies( string t ) => true;
	public override void Dispose()
	{
		Wait();
		foreach ( var m in memories.ToArray() ) Free( m );
		foreach ( var x in new List<nint>( together.Keys ) { near, queue, device } ) Tell( x, "release" );
	}

	readonly List<Memory> memories = new();
	public override Memory Card( long bytes )
	{
		var buffer = Tell( device, "newBufferWithLength:options:", (nint)(bytes = Math.Max( 1, (bytes + Block - 1) / Block ) * Block), 1 << 8 );
		if ( buffer == 0 ) throw Full( bytes );
		Tell( near, "addAllocation:", buffer );
		Tell( near, "commit" );
		memories.Add( new( (ulong)Tell( buffer, "gpuAddress" ), Tell( buffer, "contents" ), bytes, buffer, 0 ) );
		return memories[^1];
	}
	public override Memory There( long bytes ) => Card( bytes );
	public override Memory Back( long bytes ) => Card( bytes );
	public override void Free( Memory m )
	{
		Wait();
		if ( !memories.Remove( m ) ) return;
		Tell( near, "removeAllocation:", m.Buffer );
		Tell( near, "commit" );
		Tell( m.Buffer, "release" );
	}

	protected override Kernel Write( int gives, int together ) => new MetalText( together );
	protected override nint Compile( Kernel k )
	{
		var pool = objc_autoreleasePoolPush();
		nint wrong = 0, how = Tell( Tell( objc_getClass( "MTLCompileOptions" ), "alloc" ), "init" );
		Tell( how, "setLanguageVersion:", 4 << 16 );
		if ( k.Exactly ) Tell( how, "setMathMode:", 0 );
		var library = Tell( device, "newLibraryWithSource:options:error:", Text( k.ToString() ), how, (nint)(&wrong) );
		var program = library == 0 ? 0 : Tell( device, "newComputePipelineStateWithFunction:error:", Tell( Tell( library, "newFunctionWithName:", Text( "run" ) ), "autorelease" ), (nint)(&wrong) );
		if ( program == 0 ) throw new InvalidOperationException( Said( wrong ) );
		foreach ( var x in new[] { how, library } ) Tell( x, "release" );
		objc_autoreleasePoolPop( pool );
		together[program] = ((MetalText)k).Together;
		return program;
	}

	sealed class Lines : List
	{
		readonly Metal on;
		readonly nint pool = objc_autoreleasePoolPush(), list, now;

		public Lines( Metal on )
		{
			(this.on, list) = (on, Tell( Tell( on.queue, "commandBuffer" ), "retain" ));
			now = Tell( list, "computeCommandEncoderWithDispatchType:", 1 );
		}
		public override List Run( nint program, (int X, int Y, int Z) groups, params ReadOnlySpan<ulong> with )
		{
			Tell( now, "setComputePipelineState:", program );
			fixed ( ulong* w = with ) Tell( now, "setBytes:length:atIndex:", (nint)w, with.Length * 8, 0 );
			Send( now, Named( "dispatchThreadgroups:threadsPerThreadgroup:" ), new( groups.X, groups.Y, groups.Z ), new( on.together[program], 1, 1 ) );
			return this;
		}
		public override List Wait()
		{
			Tell( now, "memoryBarrierWithScope:", 1 );
			return this;
		}
		public override void Start()
		{
			Tell( now, "endEncoding" );
			on.Wait();
			Tell( on.going = list, "commit" );
			objc_autoreleasePoolPop( pool );
		}
	}
	public override List New() => new Lines( this );
	public override void Wait()
	{
		if ( going == 0 ) return;
		var (list, wrong) = (going, Tell( going, "waitUntilCompleted" ));
		wrong = Tell( list, "error" );
		going = 0;
		if ( wrong != 0 ) throw new InvalidOperationException( $"The graphics chip can't go on: {Said( wrong )}" );
		Tell( list, "release" );
	}
}
