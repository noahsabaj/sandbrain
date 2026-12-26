using System;

namespace Sandbrain;

/// <summary>
/// The sums that learning is made of. This is the edge between the trainer and whatever does them for it, and only whole batches ever go
/// across: everything that happened goes in once, each batch is only a list of which stretches to learn from, and the networks come back
/// when it's done. <see cref="Processor"/> does it on the processor. Something else could, without anything else having to know.
/// </summary>
abstract class Maths : IDisposable
{
	/// <summary>How much more or less likely a choice can get before it's left alone.</summary>
	protected const float Clip = 0.2f;

	protected readonly Ppo ppo;
	protected readonly Crew crew;
	protected readonly Kind kind;
	protected readonly int inputs, actions, remembers, along;
	protected readonly int[] groups, groupStart;
	protected Experience all;

	protected Maths( Ppo ppo, Crew crew )
	{
		(this.ppo, this.crew, kind, along) = (ppo, crew, ppo.Kind, ppo.Along);
		(inputs, actions, remembers, groups, groupStart) = (kind.Sees.Total, kind.Decides.Total, kind.Remembers, kind.Decides.Lengths, kind.Decides.Starts);
	}

	/// <summary>
	/// Take in everything that happened, and go through it with the networks as they are now, to see what everybody was remembering at the
	/// start of each stretch and how good things looked to them at each decision. It fills in <see cref="Experience.Values"/>.
	/// </summary>
	public abstract void Begin( Experience all );

	/// <summary>Learn from some of the stretches at once: go through them, work back to how every weight should have been different, and change it.</summary>
	public abstract void Learn( ReadOnlySpan<Piece> batch, Aim aim );

	/// <summary>Put the networks back where they came from, with everything it takes to carry on. Returns how it went since the beginning.</summary>
	public abstract Findings Finish();
	public virtual void Dispose() { }
}

/// <summary>A stretch of what somebody did: its first row in all the experience, how many decisions it is, and which stretch of all of them it is.</summary>
readonly record struct Piece( int From, int Steps, int Stretch );

/// <summary>What to aim for in a batch: how the advantages are spread altogether, how much trying things out is worth, and how fast to learn.</summary>
readonly record struct Aim( float Average, float Deviation, float Exploration, float Rate );

/// <summary>
/// How it went. How unsure they were, and how far off about how good things were. How much of how things turned out they saw coming, from 0 for none of
/// it to 1 for all. And how far they've moved from how they decided when they played: much over 0.02, and they're learning in bigger steps than they should.
/// </summary>
readonly record struct Findings( double Unsure, double ValueLoss, double Foreseen, double Moved )
{
	/// <param name="returns">How things turned out, added up, and their squares.</param>
	public static Findings From( double count, double unsure, double off, double returns, double squares, double moved )
	{
		count = Math.Max( 1, count );
		var spread = squares / count - returns / count * (returns / count);
		return new( unsure / count, off / count, 1 - off / count / Math.Max( spread, 1e-9 ), moved / count );
	}
}

/// <summary>
/// Everything there is to learn from, one player's decisions after another's. Each decision has a row, and everybody has one more at the end,
/// for how things stood when it was cut off. The arrays are kept for the next time, so they can be longer than they need to be.
/// </summary>
sealed class Experience
{
	/// <summary>How many players, rows and stretches there are.</summary>
	public int Players, Rows, Stretches;

	/// <summary>For each player, their first row, how many decisions they made, and their first stretch.</summary>
	public int[] Starts = [], Steps = [], FirstStretch = [];

	/// <summary>What they saw, on the network's own scale, and what they were remembering before the first of it.</summary>
	public float[] Seen = [], Remembered = [];

	/// <summary>What they chose, how likely they were to, whether that was the end of a round, and whether they came to it with nothing on their mind.</summary>
	public byte[] Choices = [], Ended = [];
	public float[] LogChances = [];
	public bool[] Fresh = [];

	/// <summary>How good things looked to them, how much better each decision went than expected, and so how good things really were.</summary>
	public float[] Values = [], Advantages = [], Returns = [];

	public static void Fit<T>( ref T[] all, long length )
	{
		if ( all.Length < length ) all = new T[length];
	}
}
