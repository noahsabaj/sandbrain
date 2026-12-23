using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>Works out the usual size of each number a player sees, so games don't have to.</summary>
sealed class Scaling
{
	const double Enough = 2_000_000;
	readonly double[] mean, square;
	double count, returnSquare, returnCount;

	/// <param name="asItIs">Leave everything the size it is.</param>
	public Scaling( int inputs, bool asItIs = false )
	{
		(mean, square) = (new double[inputs], new double[inputs]);
		if ( !asItIs ) return;
		count = returnSquare = returnCount = Enough;
		Array.Fill( square, Enough );
	}

	public float[] Middle => mean.Select( m => (float)m ).ToArray();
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
		if ( count == 0 )
		{
			var first = new float[wide];
			Ppo.Seen( fragments[0], 0, first );
			for ( var i = 0; i < wide; i++ ) mean[i] = first[i];
		}
		var middle = Middle;

		// Each worker totals up some of it, and then it's all joined to everything before
		var totals = Enumerable.Range( 0, crew.Size ).Select( _ => (Sum: new float[wide], Squares: new float[wide], Row: new float[wide]) ).ToArray();
		crew.Run( fragments.Count, ( w, n ) =>
		{
			for ( var i = 0; i < fragments[n].Steps; i++ )
			{
				Ppo.Seen( fragments[n], i, totals[w].Row );
				Rows.Change<AddOff>( totals[w].Sum, totals[w].Row, middle );
				Rows.Change<AddOffSquared>( totals[w].Squares, totals[w].Row, middle );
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

	public void Pass( Parcel p )
	{
		double[] rest = [count, returnSquare, returnCount];
		foreach ( var all in new[] { mean, square, rest } ) p.Pass( all, all.Length * 8 );
		(count, returnSquare, returnCount) = (rest[0], rest[1], rest[2]);
	}
}

/// <summary>
/// Learning from what players have done. If they have a memory, what they do now can depend on something they saw a while ago, so their
/// decisions have to be gone over in order, a stretch of time at once. Otherwise every stretch is a single decision.
/// </summary>
public sealed partial class Ppo
{
	const int BlockSize = 128, MostTogether = 1024;
	const float Lambda = 0.95f, Clip = 0.2f;

	/// <summary>
	/// How many decisions in a row are gone over together: 16, 32, 64 or 128. What players remember can only be blamed or thanked for
	/// what happens within that many of it, so somebody who has to remember things for longer needs more. It can't reach any further than
	/// each <see cref="Fragment"/> goes on for.
	/// </summary>
	public int Stretch { get; set; } = 32;

	/// <summary>
	/// What share of moments they learn to predict from. Predicting everything they sense is as much work as all the rest of
	/// learning, and one moment is much like the next, so some of them will do.
	/// </summary>
	public int PredictOneIn { get; set; } = 4;

	/// <summary>
	/// How much they're shaped by predicting what they'll sense next, and by working out what they can't. They only have so much to give, so
	/// any more than this and they get better at predicting by getting worse at playing.
	/// </summary>
	public float ForesightWeight { get; set; } = 0.1f;
	public float WonderWeight { get; set; } = 0.1f;

	/// <summary>How much of what changes from one moment to the next they see coming. 0 is no better than expecting nothing to change.</summary>
	public double Foresees { get; private set; }

	/// <summary>How much they've worked out of what they can't see. 0 is no better than always guessing what's usual, and 1 is knowing.</summary>
	public double Guesses { get; private set; }

	/// <summary>How far off they were about how good things were.</summary>
	public double ValueLoss { get; private set; }

	/// <summary>For checking: sees every network's gradients just before they're used.</summary>
	internal Action<float[][]> Peek;

	/// <summary>Working space for each thread, and what it's found.</summary>
	sealed class Worker
	{
		public Rng Rng;
		public Random Dice;
		public Network.Tape Policy, Value, Foresight;
		public double ValueLoss, Entropy, Reward, Missed, Changed, WonderMissed, WonderSpread;
		public int Count, Rounds;
	}

	/// <summary>Everything there is to learn from, one player's decisions after another's.</summary>
	sealed class Experience( int size, int inputs )
	{
		public readonly float[] Seen = new float[(long)size * inputs], Values = new float[size], Advantages = new float[size], Returns = new float[size];
	}

	/// <summary>A stretch of what somebody did: where it is in all the experience, and where in their own part of it.</summary>
	readonly record struct Piece( int From, int Steps, int Whose, int Within );

	Scaling scaling;
	Crew crew;
	Worker[] team;
	(Network Net, Network.Tape[] Tapes, float Pace)[] nets;
	(int Net, int Slice)[] slices;
	double[] lengths;
	Experience all;
	IReadOnlyList<Fragment> fragments;
	int[] starts;

	/// <summary>What each player remembered at the start of every stretch, and what they saw in the end, on the network's own scale.</summary>
	float[][] recalled, after;
	float[] usualTruth, sureness;

	(Worker[], Crew) Hire( PpoSettings s, bool eager = false )
	{
		if ( crew is not null ) return (team, crew);
		crew = new Crew( s.Workers, eager );
		var seed = rng.Next();
		team = Enumerable.Range( 0, s.Workers ).Select( w =>
		{
			var most = Remembers > 0 || foresight is not null ? MostTogether : BlockSize;
			var tape = new Network.Tape( policy, most );

			// Judging works from just what the player does: what they see, or what's on their mind if they've a memory
			return new Worker { Rng = new Rng( seed + (ulong)w ), Dice = new Random( (int)(seed >> 33) + w ), Policy = tape, Value = new Network.Tape( value, most, Remembers > 0 ? tape.After : tape.Input ), Foresight = foresight is null ? null : new Network.Tape( foresight, most ) };
		} ).ToArray();
		nets = [(policy, team.Select( k => k.Policy ).ToArray(), 1f), (value, team.Select( k => k.Value ).ToArray(), 2f), (foresight, team.Select( k => k.Foresight ).ToArray(), 2f)];
		nets = nets.Where( n => n.Net is not null ).ToArray();
		slices = nets.SelectMany( ( n, i ) => Enumerable.Range( 0, n.Net.Slices ).Select( slice => (i, slice) ) ).ToArray();
		lengths = new double[slices.Length];
		return (team, crew);
	}

	/// <summary>Let the threads go. The next time there's anything to learn, others are hired.</summary>
	void Dismiss()
	{
		crew?.Dispose();
		(crew, team, nets, slices, lengths) = (null, null, null, null, null);
	}

	/// <summary>What somebody saw at one of their decisions.</summary>
	internal static void Seen( Fragment f, int step, Span<float> to )
	{
		if ( f.Exact is null ) Rows.Widen( f.Seen.AsSpan( step * to.Length, to.Length ), to );
		else f.Exact.AsSpan( step * to.Length, to.Length ).CopyTo( to );
	}

	/// <summary>
	/// Learn from decisions that have been made, such as in a real game. It works out the scale of what players see by itself.
	/// </summary>
	/// <param name="progress">How far through training this is, from 0 to 1.</param>
	/// <returns>How uncertain the player is about its choices. 0 would be completely sure.</returns>
	public double Study( IReadOnlyList<Fragment> fragments, PpoSettings s, float progress )
	{
		if ( fragments.All( f => f.Steps == 0 ) ) return 0;
		Hire( s );
		(scaling ??= new Scaling( inputs )).Add( fragments, crew, s.Patience );
		var (middle, over, worth) = (scaling.Middle, scaling.Spread.Select( x => 1f / x ).ToArray(), scaling.RewardScale);
		var size = fragments.Sum( f => f.Steps );
		if ( all is null || all.Values.Length < size ) all = new Experience( size, inputs );
		(this.fragments, recalled, after, starts) = (fragments, new float[fragments.Count][], new float[fragments.Count][], new int[fragments.Count]);
		for ( var n = 1; n < starts.Length; n++ ) starts[n] = starts[n - 1] + fragments[n - 1].Steps;
		usualTruth = Enumerable.Range( 0, Kind.Wonders ).Select( w => fragments.Sum( f => Enumerable.Range( 0, f.Steps ).Sum( i => f.Wondered[i * Kind.Wonders + w] ) ) / size ).ToArray();

		// Guesses are judged by how much each thing usually varies, or something measured in hundreds would drown out everything else
		sureness = Enumerable.Range( 0, Kind.Wonders ).Select( w => 1f / MathF.Max( 0.01f, fragments.Sum( f => Enumerable.Range( 0, f.Steps ).Sum( i => MathF.Pow( f.Wondered[i * Kind.Wonders + w] - usualTruth[w], 2f ) ) ) / size ) / Kind.Wonders ).ToArray();

		var together = Remembers > 0 || foresight is not null ? s.BatchSize >= MostTogether * 4 ? MostTogether : MostTogether / 2 : BlockSize;
		var along = Remembers > 0 ? Stretch : 1;
		crew.Run( fragments.Count, ( _, n ) =>
		{
			void Scale( Span<float> row ) => Rows.Change<Rescale>( row, middle, over );
			for ( var i = 0; i < fragments[n].Steps; i++ )
			{
				var row = all.Seen.AsSpan( (starts[n] + i) * inputs, inputs );
				Seen( fragments[n], i, row );
				Scale( row );
			}
			Scale( after[n] = fragments[n].After.ToArray() );
			recalled[n] = new float[(fragments[n].Steps + Stretch - 1) / Stretch * Remembers];
		} );
		var side = together / Stretch;
		crew.Run( (fragments.Count + side - 1) / side, ( w, n ) => LookBack( team[w], n * side, Math.Min( fragments.Count, (n + 1) * side ), worth, s.Patience ) );

		foreach ( var k in team ) (k.Entropy, k.ValueLoss, k.Count, k.Missed, k.Changed, k.WonderMissed, k.WonderSpread) = (0, 0, 0, 0, 0, 0, 0);
		Improve( size, s, together, along, 1f - (s.Fade ? progress : 0f) );
		if ( !policy.Parameters.All( float.IsFinite ) )
			throw new Exception( "Training broke down: the network's weights are no longer numbers. Try a lower rate." );
		double Total( Func<Worker, double> what ) => team.Sum( what );
		(Foresees, Guesses) = (1 - Total( k => k.Missed ) / Math.Max( 1e-9, Total( k => k.Changed ) ), 1 - Total( k => k.WonderMissed ) / Math.Max( 1e-9, Total( k => k.WonderSpread ) ));
		ValueLoss = Total( k => k.ValueLoss ) / Math.Max( 1, Total( k => k.Count ) );
		return Total( k => k.Entropy ) / Math.Max( 1, Total( k => k.Count ) );
	}

	/// <summary>Go through what some players did, side by side, to see what they'd have remembered and how much better each decision went than expected.</summary>
	void LookBack( Worker k, int first, int last, float worth, float patience )
	{
		var players = last - first;
		var longest = fragments.Skip( first ).Take( players ).Max( f => f.Steps );
		var (memory, next, fresh) = (new float[players * Remembers], new float[players], new bool[players * Stretch]);
		for ( var p = 0; p < players; p++ ) fragments[first + p].Remembered.CopyTo( memory, p * Remembers );
		for ( var from = 0; from <= longest; from += Stretch )
		{
			// The last stretch has one more look in it, to see how things stood when it was cut off
			var steps = Math.Min( Stretch, longest + 1 - from );
			for ( var p = 0; p < players; p++ )
			{
				var f = fragments[first + p];
				if ( from < f.Steps ) Array.Copy( memory, p * Remembers, recalled[first + p], from / Stretch * Remembers, Remembers );
				for ( var t = 0; t < steps; t++ )
				{
					var (n, at) = (t * players + p, from + t);
					fresh[n] = f.Blank( at );
					var to = k.Policy.Input.AsSpan( n * inputs, inputs );
					if ( at < f.Steps ) all.Seen.AsSpan( (starts[first + p] + at) * inputs, inputs ).CopyTo( to );
					else after[first + p].CopyTo( to );
				}
			}
			if ( Remembers > 0 ) policy.Forward( k.Policy, players, steps, memory, fresh );
			value.Forward( k.Value, players * steps );
			for ( var n = 0; n < players * steps; n++ )
			{
				var (p, at) = (n % players, from + n / players);
				if ( at < fragments[first + p].Steps ) all.Values[starts[first + p] + at] = k.Value.Output[n];
				else if ( at == fragments[first + p].Steps ) next[p] = k.Value.Output[n];
			}
			Array.Copy( k.Policy.Remembered, (steps - 1) * players * Remembers, memory, 0, players * Remembers );
		}

		for ( var p = 0; p < players; p++ )
		{
			var (f, start, running) = (fragments[first + p], starts[first + p], 0f);
			for ( var i = f.Steps - 1; i >= 0; i-- )
			{
				if ( f.Ended[i] > 0 ) next[p] = running = 0f;
				running = f.Rewards[i] * worth + patience * next[p] - all.Values[start + i] + patience * Lambda * running;
				(all.Advantages[start + i], all.Returns[start + i], next[p]) = (running, running + all.Values[start + i], all.Values[start + i]);
			}
		}
	}

	/// <summary>Go over it all a few times, changing the networks a little after each batch.</summary>
	void Improve( int size, PpoSettings s, int together, int along, float left )
	{
		var (rate, exploration) = (s.Rate * MathF.Max( 0.05f, left ), s.Exploration * MathF.Max( 0.1f, left ));
		var average = all.Advantages.Take( size ).Average( a => (double)a );
		var deviation = Math.Sqrt( all.Advantages.Take( size ).Average( a => (a - average) * (a - average) ) ) + 1e-6;
		var pieces = Enumerable.Range( 0, fragments.Count ).SelectMany( n => Enumerable.Range( 0, (fragments[n].Steps + along - 1) / along ).Select( i => new Piece( starts[n] + i * along, Math.Min( along, fragments[n].Steps - i * along ), n, i * along ) ) ).ToArray();

		// If there isn't enough for a whole batch, whatever there is will have to do
		var side = Math.Min( together / along, pieces.Length );
		var blocks = Math.Clamp( s.BatchSize / together, 1, pieces.Length / side );
		for ( var epoch = 0; epoch < s.Epochs; epoch++ )
		{
			for ( var i = pieces.Length - 1; i > 0; i-- ) { var j = rng.Int( i + 1 ); (pieces[i], pieces[j]) = (pieces[j], pieces[i]); }
			for ( var from = 0; from + blocks * side <= pieces.Length; from += blocks * side )
			{
				var (start, count) = (from, 0);
				foreach ( var p in pieces.AsSpan( from, blocks * side ) ) count += p.Steps;
				var share = 1f / count;
				crew.Run( blocks, ( w, block ) => Learn( team[w], pieces.AsSpan( start + block * side, side ), along, share, (float)average, (float)deviation, exploration ) );
				Peek?.Invoke( nets.Select( n => n.Tapes.Select( t => t.Gradient ).Aggregate( new float[n.Net.Parameters.Length], ( a, b ) => a.Zip( b, ( x, y ) => x + y ).ToArray() ) ).ToArray() );
				Step( rate );
			}
		}
	}

	/// <summary>Change the networks by what every worker has found. Every slice of every network is a job of its own.</summary>
	void Step( float rate )
	{
		crew.Run( slices.Length, ( _, n ) => lengths[n] = nets[slices[n].Net].Net.SumSlice( nets[slices[n].Net].Tapes, slices[n].Slice ) );
		var whole = new double[nets.Length];
		for ( var n = 0; n < slices.Length; n++ ) whole[slices[n].Net] += lengths[n];
		foreach ( var n in nets ) n.Net.BeginStep();
		crew.Run( slices.Length, ( _, n ) => nets[slices[n].Net].Net.StepSlice( nets[slices[n].Net].Tapes, slices[n].Slice, rate * nets[slices[n].Net].Pace, whole[slices[n].Net], 0.5f ) );
		foreach ( var n in nets ) n.Net.Changed();
	}

	/// <summary>Go over some stretches of what players did, side by side, to see how the networks should have been different.</summary>
	void Learn( Worker k, ReadOnlySpan<Piece> pieces, int along, float share, float average, float deviation, float exploration )
	{
		var (side, count) = (pieces.Length, pieces.Length * along);
		Span<int> block = stackalloc int[count];
		var (fresh, start) = (new bool[count], new float[side * Remembers]);
		for ( var n = 0; n < count; n++ )
		{
			// Everybody's first step, then everybody's second. -1 for the ones after somebody's stretch has run out
			var (piece, t) = (pieces[n % side], n / side);
			block[n] = t < piece.Steps ? piece.From + t : -1;
			if ( t == 0 ) Array.Copy( recalled[piece.Whose], piece.Within / Stretch * Remembers, start, n * Remembers, Remembers );
			var to = k.Policy.Input.AsSpan( n * inputs, inputs );
			if ( t >= piece.Steps ) to.Clear();
			else all.Seen.AsSpan( block[n] * inputs, inputs ).CopyTo( to );
			fresh[n] = t < piece.Steps && fragments[piece.Whose].Blank( piece.Within + t );
		}
		policy.Forward( k.Policy, side, along, start, fresh );
		value.Forward( k.Value, count );
		Correct( k, pieces, block, share, average, deviation, exploration );
		if ( foresight is not null ) LookAhead( k, pieces, block, share );
		policy.Backward( k.Policy, side, along, fresh );
		value.Backward( k.Value, count );
	}

	/// <summary>Work out how each score and each guess of how good things were should have been different.</summary>
	void Correct( Worker k, ReadOnlySpan<Piece> pieces, ReadOnlySpan<int> block, float share, float average, float deviation, float exploration )
	{
		Span<float> p = stackalloc float[actions], logs = stackalloc float[actions], entropies = stackalloc float[groups.Length];
		for ( var n = 0; n < block.Length; n++ )
		{
			var error = k.Policy.OutputError.AsSpan( n * actions, actions );
			var (i, piece) = (block[n], pieces[n % pieces.Length]);
			error.Clear();
			k.Value.OutputError[n] = 0f;
			if ( i < 0 ) continue;
			var (f, step) = (fragments[piece.Whose], piece.Within + n / pieces.Length);
			var choices = f.Choices.AsSpan( step * groups.Length, groups.Length );

			// How likely every option is. All the groups at once, because most are too small to be worth going through four at a time
			k.Policy.Output.AsSpan( n * actions, actions ).CopyTo( logs );
			for ( var g = 0; g < groups.Length; g++ )
			{
				var (part, most) = (groupStart[g], float.MinValue);
				for ( var o = part; o < part + groups[g]; o++ ) most = MathF.Max( most, logs[o] );
				for ( var o = part; o < part + groups[g]; o++ ) logs[o] -= most;
			}
			logs.CopyTo( p );
			Rows.Change<Exp>( p );
			var now = 0f;
			for ( var g = 0; g < groups.Length; g++ )
			{
				var (total, entropy, end) = (0f, 0f, groupStart[g] + groups[g]);
				for ( var o = groupStart[g]; o < end; o++ ) total += p[o];
				var (over, less) = (1f / total, MathF.Log( total ));
				for ( var o = groupStart[g]; o < end; o++ )
				{
					p[o] *= over;
					logs[o] -= less;
					entropy -= p[o] * logs[o];
				}
				k.Entropy += entropies[g] = entropy;
				now += logs[groupStart[g] + choices[g]];
			}

			// Do it more if it went better than expected and less if it went worse, but not once it's already changed a lot
			var advantage = (all.Advantages[i] - average) / deviation;
			var ratio = MathF.Exp( Math.Clamp( now - f.LogChances[step], -10f, 10f ) );
			var push = (advantage > 0f ? ratio > 1f + Clip : ratio < 1f - Clip) ? 0f : -advantage * ratio;
			for ( var g = 0; g < groups.Length; g++ )
			{
				// d(entropy)/d(score) = -p (log p + entropy)
				for ( var o = groupStart[g]; o < groupStart[g] + groups[g]; o++ )
					error[o] = p[o] * (exploration * (logs[o] + entropies[g]) - push) * share;
				error[groupStart[g] + choices[g]] += push * share;
			}

			var difference = k.Value.Output[n] - all.Returns[i];
			k.Value.OutputError[n] = difference * share;
			k.ValueLoss += difference * difference;
			k.Count++;
		}
	}

	/// <summary>
	/// Predicting what comes next. From what's on a player's mind and what they've just decided to do, a second network predicts
	/// everything they'll sense a moment later, and guesses at things they can't sense at all. Its mistakes teach the player's own network
	/// what's worth noticing and what's worth remembering.
	/// </summary>
	void LookAhead( Worker k, ReadOnlySpan<Piece> pieces, ReadOnlySpan<int> block, float share )
	{
		var (tape, mind, answers, wonders) = (k.Foresight, policy.Mind, inputs + Kind.Wonders, Kind.Wonders);
		var wide = mind + actions;

		// The ones to predict, together at the front
		Span<int> picked = stackalloc int[block.Length];
		var count = 0;
		for ( var n = k.Rng.Int( PredictOneIn ); n < block.Length; n += PredictOneIn )
			if ( block[n] >= 0 ) picked[count++] = n;
		if ( count == 0 ) return;
		for ( var c = 0; c < count; c++ )
		{
			var n = picked[c];
			var did = tape.Input.AsSpan( c * wide + mind, actions );
			var piece = pieces[n % pieces.Length];
			Array.Copy( k.Policy.After, n * mind, tape.Input, c * wide, mind );
			did.Clear();
			for ( var g = 0; g < groups.Length; g++ ) did[groupStart[g] + fragments[piece.Whose].Choices[(piece.Within + n / pieces.Length) * groups.Length + g]] = 1f;
		}
		foresight.Forward( tape, count );

		Span<float> change = stackalloc float[inputs];
		for ( var c = 0; c < count; c++ )
		{
			var n = picked[c];
			var (piece, i) = (pieces[n % pieces.Length], block[n]);
			var (f, step) = (fragments[piece.Whose], piece.Within + n / pieces.Length);
			Span<float> error = tape.OutputError.AsSpan( c * answers, answers ), said = tape.Output.AsSpan( c * answers, answers );
			error.Clear();

			// A new round has nothing to do with how the last one ended
			if ( f.Ended[step] == 0 )
			{
				ReadOnlySpan<float> next = step + 1 < f.Steps ? all.Seen.AsSpan( (i + 1) * inputs, inputs ) : after[piece.Whose];
				double Off( ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> room )
				{
					a.CopyTo( room );
					Rows.Change<AddScaled>( room, b, by: -1f );
					return Rows.Dot( room, room );
				}
				k.Missed += Off( said[..inputs], next, change );
				k.Changed += Off( next, all.Seen.AsSpan( i * inputs, inputs ), change );
				Rows.Change<OffBy>( error[..inputs], said[..inputs], next, by: share * PredictOneIn * ForesightWeight / inputs );
			}
			for ( var w = 0; w < wonders; w++ )
			{
				var truth = f.Wondered[step * wonders + w];
				var off = said[inputs + w] - truth;
				k.WonderMissed += off * off;
				k.WonderSpread += (truth - usualTruth[w]) * (truth - usualTruth[w]);
				error[inputs + w] = Math.Clamp( off * sureness[w], -10f, 10f ) * share * PredictOneIn * WonderWeight;
			}
		}
		foresight.Backward( tape, count, toInputs: true );
		for ( var c = 0; c < count; c++ ) Array.Copy( tape.Errors[0], c * wide, k.Policy.AlsoWrong, picked[c] * mind, mind );
	}
}
