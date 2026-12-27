using System;
using System.Collections.Generic;

namespace Sandbrain;

/// <summary>
/// A graphics card: memory, programs, and lists of things for it to do, one list at a time. <see cref="Vulkan"/> is the card in a PC and
/// <see cref="Metal"/> is a Mac's. Programs are described once, with a <see cref="Kernel"/>, and each of them writes them down its own way.
/// </summary>
abstract unsafe class Gpu : IDisposable
{
	/// <summary>How many numbers, or rows, are done together. Rows on the card are always a multiple of this long, with zeros at the end.</summary>
	public const int Tile = 64;
	public static int Up( int x ) => (x + Tile - 1) / Tile * Tile;

	/// <summary>It isn't an OutOfMemoryException, because if nobody catches one of those all that .NET says on a PC is that it's out of memory.</summary>
	protected static Exception Full( long bytes ) => new InvalidOperationException( $"There's no room on the graphics card for {bytes / 1e6:N0} MB more. Close whatever else is using it, or practise with fewer players or a smaller network" );

	/// <summary>The one there is. If it can't do this, it says why.</summary>
	public static Gpu Find() => OperatingSystem.IsMacOS() ? new Metal() : new Vulkan();
	public string Name { get; protected init; }
	public abstract void Dispose();

	/// <summary>Whether it has something just for multiplying tables of these numbers.</summary>
	public abstract bool Multiplies( string t );

	/// <summary>Some of its memory. If this side can see it, At is where it is here.</summary>
	public readonly record struct Memory( ulong Address, nint At, long Bytes, nint Buffer, nint Kept )
	{
		public Span<T> As<T>() where T : unmanaged => new( (void*)At, checked((int)(Bytes / sizeof( T ))) );
	}

	/// <summary>Memory on the card, full of zeros, memory that's written here and used there, and memory for answers to come back in.</summary>
	public abstract Memory Card( long bytes );
	public abstract Memory There( long bytes );
	public abstract Memory Back( long bytes );
	protected readonly HashSet<Memory> memories = new();

	public void Free( Memory m )
	{
		Wait();
		if ( memories.Remove( m ) ) Release( m );
	}
	protected abstract void Release( Memory m );

	/// <summary>How much is taken for this many bytes: whole blocks, and at least one.</summary>
	protected static long Blocks( long bytes ) => Math.Max( 1, (bytes + Block - 1) / Block ) * Block;

	/// <summary>Things for it to do. Whatever isn't kept apart by a Wait can happen at the same time.</summary>
	public abstract class List
	{
		public abstract List Run( nint program, (int X, int Y, int Z) groups, params ReadOnlySpan<ulong> with );
		public abstract List Wait();

		/// <summary>Start on it once the last list is done, and carry on here without waiting.</summary>
		public abstract void Start();
	}
	public abstract List New();

	/// <summary>The list that's being done, if there is one.</summary>
	protected nint going;

	/// <summary>Wait until there's nothing left to do.</summary>
	public void Wait()
	{
		var list = going;
		going = 0;
		if ( list != 0 ) Finish( list );
	}

	/// <summary>Wait for a list, and let go of it.</summary>
	protected abstract void Finish( nint list );

	// --- Programs ---

	protected abstract Kernel Write( int gives, int together );
	protected abstract nint Compile( Kernel k );
	readonly Dictionary<(object Label, int Arguments, int Threads), nint> programs = new();

	// A different policy, optimizer or opponent often emits exactly the same native program.
	// Reuse only within this device. The driver owns one handle for the whole lifetime of the GPU.
	const int SourceBudget = 4 * 1024 * 1024;
	int stored;
	readonly Dictionary<(int Hash, int Width, bool Exact), (byte[] Code, nint Handle)> emitted = new();
	internal int Reused { get; private set; }
	internal int Compiled => programs.Count - Reused;

	protected nint AlreadyCompiled( ReadOnlySpan<byte> source, int width, bool exact, out (int, int, bool) key )
	{
		var hash = new HashCode();
		hash.AddBytes( source );
		key = (hash.ToHashCode(), width, exact);
		if ( !emitted.TryGetValue( key, out var entry ) || !source.SequenceEqual( entry.Code ) ) return 0;
		Reused++;
		return entry.Handle;
	}

	protected void RecordProgram( (int, int, bool) key, ReadOnlySpan<byte> source, nint handle )
	{
		if ( handle == 0 || source.Length > SourceBudget - stored || emitted.ContainsKey( key ) ) return;
		emitted.Add( key, (source.ToArray(), handle) );
		stored += source.Length;
	}

	protected void ClearPrograms()
	{
		programs.Clear();
		emitted.Clear();
		stored = Reused = 0;
	}

	/// <summary>A program, which is written the first time it's wanted.</summary>
	/// <param name="which">Something that tells it from all the others.</param>
	/// <param name="gives">How many numbers it's given each time.</param>
	/// <param name="together">How many go through it together.</param>
	public nint Program( object which, int gives, int together, Action<Kernel> write )
	{
		var key = (which, gives, together);
		if ( programs.TryGetValue( key, out var program ) ) return program;
		var k = Write( gives, together );
		write( k );
		return programs[key] = Compile( k );
	}

	/// <summary>A number to give to a program, that isn't a whole one.</summary>
	public static ulong Number( float x ) => BitConverter.SingleToUInt32Bits( x );

	/// <summary>Move this many bytes, or without anywhere to move them from, fill them with zeros. It goes a block at a time, and might move a little more than it's asked to.</summary>
	public List Move( List list, ulong from, ulong to, long bytes ) => list.Run( Program( ("move", from == 0), 2, Tile, k => k.Each( Block / 4, Tile, i =>
	{
		i += k.Group( 0 ) * (Block / 4) + k.Index;
		k.Store( k.Given( 1 ), i, from == 0 ? k.Const( "u32", 0 ) : k.Load( "u32", k.Given( 0 ), i ) );
	} ) ), ((int)((bytes + Block - 1) / Block), 1, 1), from, to );

	/// <summary>Memory comes in blocks of this many bytes.</summary>
	protected const int Block = 4096;

	public void Send<T>( ReadOnlySpan<T> from, Memory to ) where T : unmanaged
	{
		Wait();
		if ( this is Metal && to.At != 0 )
		{
			var data = to.As<T>();
			from.CopyTo( data );
			data[from.Length..].Clear();
			return;
		}
		var through = There( to.Bytes );
		from.CopyTo( through.As<T>() );
		Move( New(), through.Address, to.Address, to.Bytes ).Start();
		Wait();
		Free( through );
	}
	public T[] Fetch<T>( Memory from ) where T : unmanaged
	{
		if ( this is Metal && from.At != 0 ) { Wait(); return from.As<T>().ToArray(); }
		var through = Back( from.Bytes );
		Move( New(), from.Address, through.Address, from.Bytes ).Start();
		Wait();
		var to = through.As<T>().ToArray();
		Free( through );
		return to;
	}
}
