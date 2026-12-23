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
	public void Pass( ref long x ) { if ( to is null ) x = from.ReadInt64(); else to.Write( x ); }
	public void Pass( ref float x ) { if ( to is null ) x = from.ReadSingle(); else to.Write( x ); }
	public void Pass( ref string x ) { if ( to is null ) x = from.ReadString(); else to.Write( x ); }

	/// <summary>A list of numbers, along with how many there are. Null is the same as none.</summary>
	public void Pass( ref int[] x ) { var n = x?.Length ?? 0; Pass( ref n ); if ( to is null ) x = new int[n]; Pass( x, n * 4 ); }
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

	public void Dispose() => stream.Dispose();
}

/// <summary>What the games are asked to do.</summary>
public sealed class PracticeSettings
{
	public string Scene { get; set; }

	/// <summary>Copies of the scene in each game. They share static variables, so use 1 if the game relies on those.</summary>
	public int Copies { get; set; } = 8;

	/// <summary>Seconds of game time in each frame.</summary>
	public float Frame { get; set; } = 0.02f;

	/// <summary>Leave character models on, for games that depend on them, such as for hitboxes on bones.</summary>
	public bool Bodies { get; set; }

	/// <summary>Say where the time goes, every few seconds.</summary>
	public bool Measure { get; set; }

	/// <summary>A tester is playing the game as people would, so nobody in it is practising.</summary>
	public bool Playtest { get; set; }
}

/// <summary>One kind of player: what they see and decide, and how they're to learn. It's what a game tells the trainer first.</summary>
public sealed class Kind
{
	public string Name = "";
	public int Inputs, Memory, Notes, Wonders;
	public int[] Choices = [], Hidden = [];
	public float[] Habits;
	public float Patience;
	public bool LooksAhead;
	public int Remembers => Memory + Notes * Notebook.PageSize;

	public void Pass( Parcel p )
	{
		var ahead = LooksAhead ? 1 : 0;
		p.Pass( ref Name );
		p.Pass( ref Inputs );
		p.Pass( ref Memory );
		p.Pass( ref Notes );
		p.Pass( ref Wonders );
		p.Pass( ref Choices );
		p.Pass( ref Hidden );
		p.Pass( ref Habits );
		p.Pass( ref Patience );
		p.Pass( ref ahead );
		LooksAhead = ahead == 1;
	}
}

/// <summary>What the trainer gives the games each time it's learned something: how far through practice it is, and the latest networks.</summary>
public sealed class Lesson
{
	public int Version;
	public float Progress;
	public int[] Sizes, AheadSizes;
	public float[] Weights, AheadWeights, Spread;

	public void Pass( Parcel p )
	{
		p.Pass( ref Version );
		p.Pass( ref Progress );
		p.Pass( ref Sizes );
		p.Pass( ref Weights );
		p.Pass( ref AheadSizes );
		p.Pass( ref AheadWeights );
		p.Pass( ref Spread );
	}
}

/// <summary>One player's decisions in order.</summary>
public sealed class Fragment
{
	/// <summary>The most decisions there can be in one.</summary>
	public const int Longest = 64;

	/// <summary>Which of the trainer's networks made them, and how many there are.</summary>
	public int Version, Steps;

	/// <summary>
	/// Everything they saw, as 16-bit numbers. That's half the room, and as fine as anybody's senses need to be. If any of
	/// them is too big for that, <see cref="Exact"/> has them all in full.
	/// </summary>
	public short[] Seen;
	public float[] Exact;

	/// <summary>
	/// What they chose, the log of how likely they were to, what they got for it, and whether that was the end of a round: 1 if it was, or 2
	/// if they only stopped playing for a while, and remember everything when they come back.
	/// </summary>
	public byte[] Choices, Ended;
	public float[] LogChances, Rewards;

	/// <summary>Whether they lost everything they were remembering between this decision and the next, in the middle of a round.</summary>
	public byte[] Forgot;

	/// <summary>What they saw after the last decision, to judge how things stood when it was cut off.</summary>
	public float[] After;

	/// <summary>What they remembered before the first decision.</summary>
	public float[] Remembered;

	/// <summary>
	/// The truth, at each decision, about things they couldn't see but should be trying to work out. It's only for
	/// learning from, so knowing it isn't cheating: they never get to see it, only how good their guess was.
	/// </summary>
	public float[] Wondered;

	public Fragment( Kind kind, int longest = Longest )
	{
		Seen = new short[longest * kind.Inputs];
		(Choices, Ended, Forgot) = (new byte[longest * kind.Choices.Length], new byte[longest], new byte[longest]);
		(LogChances, Rewards, Wondered) = (new float[longest], new float[longest], new float[longest * kind.Wonders]);
		(After, Remembered) = (new float[kind.Inputs], new float[kind.Remembers]);
	}

	/// <summary>Whether they came to this decision with nothing on their mind, because of what happened after the one before.</summary>
	public bool Blank( int step ) => step > 0 && step <= Steps && (Ended[step - 1] == 1 || Forgot[step - 1] != 0);

	/// <summary>Empty it, to be used again.</summary>
	public void Clear() => (Steps, Exact) = (0, null);

	/// <summary>Keep what somebody sees as they make their next decision.</summary>
	public void See( ReadOnlySpan<float> seen )
	{
		var start = Steps * seen.Length;
		var big = false;
		for ( var i = 0; i < seen.Length; i++ )
		{
			Seen[start + i] = BitConverter.HalfToInt16Bits( (Half)seen[i] );
			big |= seen[i] is > 1000f or < -1000f;
		}
		if ( Exact is null && big )
		{
			Exact = new float[Seen.Length];
			for ( var i = 0; i < start; i++ ) Exact[i] = (float)BitConverter.Int16BitsToHalf( Seen[i] );
		}
		if ( Exact is not null ) seen.CopyTo( Exact.AsSpan( start ) );
	}

	/// <summary>Put it in a parcel, or take it out of one.</summary>
	public void Pass( Parcel p, Kind kind )
	{
		var exact = Exact is null ? 0 : 1;
		p.Pass( ref Version );
		p.Pass( ref Steps );
		p.Pass( ref exact );
		if ( exact == 1 ) p.Pass( Exact ??= new float[Seen.Length], Steps * kind.Inputs * 4 );
		else p.Pass( Seen, Steps * kind.Inputs * 2 );
		p.Pass( Choices, Steps * kind.Choices.Length );
		p.Pass( Ended, Steps );
		p.Pass( Forgot, Steps );
		foreach ( var (all, length) in new[] { (LogChances, Steps), (Rewards, Steps), (Wondered, Steps * kind.Wonders), (After, kind.Inputs), (Remembered, kind.Remembers) } ) p.Pass( all, length * 4 );
	}
}
