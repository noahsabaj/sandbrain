using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>Works out the usual size of each number a player sees, so games don't have to.</summary>
sealed class Scaling
{
	const double Enough = 2_000_000;
	readonly double[] mean, square, totals = new double[3];
	ref double count => ref totals[0];
	ref double returnSquare => ref totals[1];
	ref double returnCount => ref totals[2];
	public (string, Array)[] Pieces => [("usual middles", mean), ("usual spreads", square), ("totals", totals)];

	/// <param name="asItIs">Leave everything the size it is.</param>
	public Scaling( int inputs, bool asItIs = false )
	{
		(mean, square) = (new double[inputs], new double[inputs]);
		if ( !asItIs ) return;
		count = returnSquare = returnCount = Enough;
		Array.Fill( square, Enough );
	}

	public float[] Middle => mean.Select( m => (float)m ).ToArray();
	public float[] Over => Spread.Select( x => 1f / x ).ToArray();
	public float[] Spread => square.Select( q => count == 0 ? 1f : (float)Math.Max( Math.Sqrt( q / count ), 1e-2 ) ).ToArray();
	public bool KnowsNothing => count == 0;

	/// <summary>Rewards are judged by the usual size of what they add up to.</summary>
	public float RewardScale => returnCount < 1 ? 1f : (float)(1.0 / Math.Max( Math.Sqrt( returnSquare / returnCount ), 1e-3 ));

	/// <summary>Settles down after a while, so what the network has learned keeps its meaning.</summary>
	public void Add( IReadOnlyList<Fragment> fragments, Crew crew, float patience )
	{
		foreach ( var f in fragments )
		{
			var running = 0.0;
			for ( var i = f.Steps - 1; i >= 0 && returnCount < Enough; i--, returnCount++ )
			{
				running = f.Rewards[i] + (f.Ended[i] > 0 ? 0 : patience * running);
				returnSquare += running * running;
			}
		}
		if ( count >= Enough ) return;

		// Everything's measured from about where it usually is, or from the first thing seen if that isn't known yet. Measured from zero,
		// rounding could swamp the differences, and a sense that never changes could even seem to vary by less than nothing
		var wide = mean.Length;
		for ( var i = 0; i < wide && count == 0; i++ ) mean[i] = fragments[0].Seen[i];
		var middle = Middle;

		// Each worker totals up some of it, and then it's all joined to everything before
		var totals = Enumerable.Range( 0, crew.Size ).Select( _ => (Sum: new float[wide], Squares: new float[wide]) ).ToArray();
		crew.Run( fragments.Count, ( w, n ) =>
		{
			for ( var i = 0; i < fragments[n].Steps; i++ )
			{
				var row = fragments[n].Seen.AsSpan( i * wide, wide );
				Rows.Change<AddOff>( totals[w].Sum, row, middle );
				Rows.Change<AddOffSquared>( totals[w].Squares, row, middle );
			}
		} );
		var rows = fragments.Sum( f => f.Steps );
		for ( var i = 0; i < wide; i++ )
		{
			var off = totals.Sum( t => (double)t.Sum[i] ) / rows;
			square[i] += Math.Max( 0, totals.Sum( t => (double)t.Squares[i] ) - off * off * rows ) + off * off * count * rows / (count + rows);
			mean[i] += off * rows / (count + rows);
		}
		count += rows;
	}
}

/// <summary>Learning from what players have done: getting it all together, working out how each decision turned out, and going over it a few times.</summary>
public sealed partial class Ppo
{
	internal const int BlockSize = 128;
	/// <summary>How much of what came later counts towards how well a decision went, here and on the card.</summary>
	internal const float Lambda = 0.95f;

	/// <summary>
	/// How many decisions in a row are gone over together: 16, 32, 64 or 128. What players remember can only be blamed or thanked for
	/// what happens within that many of it, so somebody who has to remember things for longer needs more. It can't reach any further than
	/// each <see cref="Fragment"/> goes on for.
	/// </summary>
	public int Stretch { get; init; } = 32;

	/// <summary>How many decisions in a row belong together: a stretch, or just the one if there's nothing to remember.</summary>
	internal int Along => Remembers > 0 ? Stretch : 1;

	/// <summary>How the last <see cref="Study"/> went: how far off they were about how good things were, how much of it they saw coming, and how far they moved from how they'd played.</summary>
	public double ValueLoss { get; private set; }
	public double Foreseen { get; private set; }
	public double Moved { get; private set; }

	/// <summary>For checking: sees every network's gradients just before they're used.</summary>
	internal Action<float[][]> Peek;

	Scaling scaling;
	Crew crew;
	Maths maths;
	readonly Experience all = new();

	/// <summary>Get everybody together.</summary>
	void Hire( PpoSettings s )
	{
		crew = new Crew( s.Workers );
		try
		{
			// Fragment evaluation visits a tile of complete stretches at once,
			// even when a stateless policy learns one decision at a time.
			int workspace = s.Graphics ? Math.Max( checked( Gpu.Tile * Stretch ), Math.Clamp( s.BatchSize, 1, 65536 ) ) : 0;
			maths = s.Graphics ? new GpuMaths( this, crew, policy, value, workspace: workspace ) : new Processor( this, crew, policy, value );
		}
		catch
		{
			crew.Dispose();
			crew = null;
			throw;
		}
	}

	/// <summary>Let the threads go. The next time there's anything to learn, others are hired.</summary>
	internal void Dismiss()
	{
		maths?.Dispose();
		crew?.Dispose();
		(crew, maths) = (null, null);
	}

	/// <summary>
	/// Learn from decisions that have been made, such as in a real game. It works out the scale of what players see by itself.
	/// </summary>
	/// <param name="progress">How far through training this is, from 0 to 1.</param>
	/// <returns>How uncertain the player is about its choices. 0 would be completely sure.</returns>
	public double Study( IReadOnlyList<Fragment> fragments, PpoSettings s, float progress )
	{
		(settings, Decisions) = (s, Decisions + fragments.Sum( f => (long)f.Steps ));
		if ( fragments.All( f => f.Steps == 0 ) ) return 0;
		if ( maths is null ) Hire( s );
		scaling.Add( fragments, crew, s.Patience );
		Collect( fragments );
		maths.Begin( all );
		crew.Run( fragments.Count, ( _, n ) => Judge( fragments[n], all.Starts[n], scaling.RewardScale, s.Patience ) );
		Improve( s, 1f - (s.Fade ? progress : 0f) );
		var found = maths.Finish();
		if ( !policy.Parameters.All( float.IsFinite ) )
			throw new Exception( "Training broke down: the network's weights are no longer numbers. Try a lower rate." );
		(ValueLoss, Foreseen, Moved) = (found.ValueLoss, found.Foreseen, found.Moved);
		return found.Unsure;
	}

	/// <summary>Put what everybody did in one place, on the network's own scale.</summary>
	void Collect( IReadOnlyList<Fragment> fragments )
	{
		(all.Players, all.Rows, all.Stretches) = (fragments.Count, 0, 0);
		Experience.Fit( ref all.Starts, all.Players );
		Experience.Fit( ref all.Steps, all.Players );
		Experience.Fit( ref all.FirstStretch, all.Players );
		for ( var n = 0; n < fragments.Count; n++ )
		{
			(all.Starts[n], all.Steps[n], all.FirstStretch[n]) = (all.Rows, fragments[n].Steps, all.Stretches);
			(all.Rows, all.Stretches) = (all.Rows + fragments[n].Steps + 1, all.Stretches + (fragments[n].Steps + Stretch - 1) / Stretch);
		}
		Experience.Fit( ref all.Seen, (long)all.Rows * inputs );
		Experience.Fit( ref all.Remembered, all.Players * Remembers );
		Experience.Fit( ref all.Choices, all.Rows * groups.Length );
		Experience.Fit( ref all.Ended, all.Rows );
		Experience.Fit( ref all.Fresh, all.Rows );
		Experience.Fit( ref all.LogChances, all.Rows );
		Experience.Fit( ref all.Values, all.Rows );
		Experience.Fit( ref all.Advantages, all.Rows );
		Experience.Fit( ref all.Returns, all.Rows );

		var (middle, over) = (scaling.Middle, scaling.Over);
		crew.Run( fragments.Count, ( _, n ) =>
		{
			var (f, start) = (fragments[n], all.Starts[n]);
			Array.Copy( f.Seen, 0, all.Seen, start * inputs, f.Steps * inputs );
			f.After.CopyTo( all.Seen, (start + f.Steps) * inputs );
			for ( var i = 0; i <= f.Steps; i++ )
			{
				Rows.Change<Rescale>( all.Seen.AsSpan( (start + i) * inputs, inputs ), middle, over );
				all.Fresh[start + i] = f.Blank( i );
			}
			f.Remembered.CopyTo( all.Remembered, n * Remembers );
			Array.Copy( f.Choices, 0, all.Choices, start * groups.Length, f.Steps * groups.Length );
			Array.Copy( f.Ended, 0, all.Ended, start, f.Steps );
			Array.Copy( f.LogChances, 0, all.LogChances, start, f.Steps );
		} );
	}

	/// <summary>Work back through what somebody did, to see how much better each decision went than expected.</summary>
	void Judge( Fragment f, int start, float worth, float patience )
	{
		var (running, next) = (0f, all.Values[start + f.Steps]);
		for ( var i = f.Steps - 1; i >= 0; i-- )
		{
			if ( f.Ended[i] > 0 ) next = running = 0f;
			running = f.Rewards[i] * worth + patience * next - all.Values[start + i] + patience * Lambda * running;
			(all.Advantages[start + i], all.Returns[start + i], next) = (running, running + all.Values[start + i], all.Values[start + i]);
		}
	}

	/// <summary>Go over it all a few times, changing the networks a little after each batch.</summary>
	void Improve( PpoSettings s, float left )
	{
		var (along, count) = (Along, all.Rows - all.Players);
		var pieces = Enumerable.Range( 0, all.Players ).SelectMany( n => Enumerable.Range( 0, (all.Steps[n] + along - 1) / along ).Select( i => new Piece( all.Starts[n] + i * along, Math.Min( along, all.Steps[n] - i * along ), all.FirstStretch[n] + i * along / Stretch ) ) ).ToArray();
		var (average, spread) = (0.0, 0.0);
		foreach ( var p in pieces ) foreach ( var a in all.Advantages.AsSpan( p.From, p.Steps ) ) average += a;
		average /= count;
		foreach ( var p in pieces ) foreach ( var a in all.Advantages.AsSpan( p.From, p.Steps ) ) spread += (a - average) * (a - average);
		var aim = new Aim( (float)average, (float)(Math.Sqrt( spread / count ) + 1e-6), s.Exploration * MathF.Max( 0.1f, left ), s.Rate * MathF.Max( 0.05f, left ) );

		// If there isn't enough for a whole batch, whatever there is will have to do
		var batch = Math.Clamp( s.BatchSize / along, 1, pieces.Length );
		for ( var epoch = 0; epoch < s.Epochs; epoch++ )
		{
			luck.Shuffle( pieces );
			for ( var from = 0; from < pieces.Length; from += batch )
				maths.Learn( pieces.AsSpan( from, Math.Min( batch, pieces.Length - from ) ), aim );
		}
	}
}
