using System;
using System.IO;

namespace Sandbrain;

/// <summary>
/// Passes things between a game and the trainer, or keeps them in a file. The same code does both directions, so that they can't disagree
/// about what comes next.
/// </summary>
public sealed class Parcel : IDisposable
{
	readonly MemoryStream stream;
	readonly BinaryReader from;
	readonly BinaryWriter to;
	byte[] room = [];
	short[] brief = [];

	/// <summary>An empty one to put things in.</summary>
	public Parcel()
	{
		to = new BinaryWriter( stream = new MemoryStream() );
		to.Write( 0 );
	}

	/// <summary>One to take things out of. The whole of it has to be there: see <see cref="IsWhole"/>.</summary>
	public Parcel( byte[] bytes, int length )
	{
		from = new BinaryReader( stream = new MemoryStream( bytes, 0, length ) );
		from.ReadInt32();
	}

	/// <summary>Whether things are being taken out of it.</summary>
	public bool IsReading => to is null;

	/// <summary>The length comes first, so whoever's reading can tell when it has all arrived.</summary>
	public static bool IsWhole( byte[] bytes, int length ) => length >= 8 && BitConverter.ToInt32( bytes, 0 ) == length;
	public byte[] Seal()
	{
		to.Flush();
		var bytes = stream.ToArray();
		BitConverter.TryWriteBytes( bytes.AsSpan( 0, 4 ), bytes.Length );
		return bytes;
	}

	public void Pass( ref int x ) { if ( to is null ) x = from.ReadInt32(); else to.Write( x ); }
	public void Pass( ref float x ) { if ( to is null ) x = from.ReadSingle(); else to.Write( x ); }
	public void Pass( ref string x ) { if ( to is null ) x = from.ReadString(); else to.Write( x ); }

	/// <summary>A list of numbers, along with how many there are. Null is the same as none.</summary>
	public void Pass( ref int[] x ) { var n = x?.Length ?? 0; Pass( ref n ); if ( to is null ) x = new int[n]; Pass( x, n * 4 ); }
	public void Pass( ref byte[] x ) { var n = x?.Length ?? 0; Pass( ref n ); if ( to is null ) x = new byte[n]; Pass( x, n ); }
	public void Pass( ref float[] x ) { var n = x?.Length ?? 0; Pass( ref n ); if ( to is null ) x = new float[n]; Pass( x, n * 4 ); }

	/// <summary>The start of a list of numbers that's already long enough.</summary>
	public void Pass( Array x, int bytes )
	{
		if ( bytes == 0 ) return;
		if ( room.Length < bytes ) room = new byte[bytes];
		if ( to is null && from.Read( room, 0, bytes ) < bytes ) throw new EndOfStreamException();
		if ( to is not null ) Buffer.BlockCopy( x, 0, room, 0, bytes );
		if ( to is not null ) to.Write( room, 0, bytes );
		else Buffer.BlockCopy( room, 0, x, 0, bytes );
	}

	/// <summary>The same in 16 bits each, which is half the room and as fine as anybody's senses need to be. If any of them is too big for that, they go in full.</summary>
	public void PassBriefly( float[] x, int count )
	{
		var big = 0;
		for ( var i = 0; i < count && !IsReading; i++ ) if ( x[i] is > 1000f or < -1000f ) big = 1;
		Pass( ref big );
		if ( big == 1 )
		{
			Pass( x, count * 4 );
			return;
		}
		if ( brief.Length < count ) brief = new short[count];
		for ( var i = 0; i < count && !IsReading; i++ ) brief[i] = BitConverter.HalfToInt16Bits( (Half)x[i] );
		Pass( brief, count * 2 );
		for ( var i = 0; i < count && IsReading; i++ ) x[i] = (float)BitConverter.Int16BitsToHalf( brief[i] );
	}

	public void Dispose() => stream.Dispose();
}
