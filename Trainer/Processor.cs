using System;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Learning, on the processor. A batch is cut into chunks that any thread can do by itself. If they have a memory, what they do now can
/// depend on something they saw a while ago, so their decisions have to be gone over in order, a stretch of time at once.
/// </summary>
sealed class Processor : IMaths
{
	const int MostTogether = 1024;
	const float Clip = 0.2f;

	/// <summary>Working space for each thread, and what it's found.</summary>
	sealed class Worker
	{
		public Network.Tape Policy, Value;
		public double ValueLoss, Entropy, Returns, Squares, Moved;
		public int Count;
	}

	readonly Ppo ppo;
	readonly Kind kind;
	readonly Network policy, value;
	readonly Crew crew;
	readonly Worker[] team;
	readonly (Network Net, Network.Tape[] Tapes, float Pace)[] nets;
	readonly (int Net, int Slice)[] slices, packs;
	readonly double[] lengths;
	readonly int inputs, actions, along, most;
	readonly int[] groups, groupStart;
	Experience all;

	/// <summary>What was being remembered at the start of every stretch.</summary>
	float[] recalled = [];

	public Processor( Ppo ppo, Crew crew, Network policy, Network value )
	{
		(this.ppo, this.crew, this.policy, this.value, kind, along) = (ppo, crew, policy, value, ppo.Kind, ppo.Along);
		(inputs, actions, groups, groupStart) = (kind.Sees.Total, kind.Decides.Total, kind.Decides.Lengths, kind.Decides.Starts);
		most = kind.Remembers > 0 ? MostTogether : Ppo.BlockSize;
		team = Enumerable.Range( 0, crew.Size ).Select( _ =>
		{
			// Judging works from just what the player does: what they see, or what's on their mind if they've a memory
			var tape = new Network.Tape( policy, most );
			return new Worker { Policy = tape, Value = new Network.Tape( value, most, kind.Remembers > 0 ? tape.Mind : tape.Input ) };
		} ).ToArray();
		nets = [(policy, team.Select( k => k.Policy ).ToArray(), 1f), (value, team.Select( k => k.Value ).ToArray(), 2f)];
		(int, int)[] Each( Func<Network, int> parts ) => nets.SelectMany( ( n, i ) => Enumerable.Range( 0, parts( n.Net ) ).Select( part => (i, part) ) ).ToArray();
		(slices, packs) = (Each( n => n.Slices ), Each( n => n.Packs ));
		lengths = new double[slices.Length];
	}

	public void Dispose() { }

	/// <summary>
	/// How many decisions go through together. The more there are, the less work each of them is, up to a point. But when there are only a few
	/// chunks, most of the threads have nothing to do, and everybody waits for the slowest. The hardware in Apple's chips is best with a lot at once.
	/// </summary>
	int Together( int decisions ) => crew.Size == 1 ? most == Ppo.BlockSize || decisions >= MostTogether * 4 ? most : most / 2 : Matrix.HasHardware ? Math.Clamp( decisions / (crew.Size * 2), Math.Min( 512, most ), most ) : Math.Clamp( decisions / (crew.Size * 4), 64, Math.Min( 256, most ) );

	public void Begin( Experience all )
	{
		this.all = all;
		foreach ( var k in team ) (k.Entropy, k.ValueLoss, k.Count, k.Returns, k.Squares, k.Moved) = (0, 0, 0, 0, 0, 0);
		Experience.Fit( ref recalled, (long)all.Stretches * kind.Remembers );
		var side = Math.Max( 1, Together( all.Rows ) / ppo.Stretch );
		crew.Run( (all.Players + side - 1) / side, ( w, n ) => LookBack( team[w], n * side, Math.Min( all.Players, (n + 1) * side ) ) );
	}

	/// <summary>Go through what some players did, side by side, to see what they'd have remembered and how good things would have looked.</summary>
	void LookBack( Worker k, int first, int last )
	{
		var (players, remembers, stretch) = (last - first, kind.Remembers, ppo.Stretch);
		var longest = all.Steps.AsSpan( first, players ).ToArray().Max();
		var (memory, fresh) = (all.Remembered.AsSpan( first * remembers, players * remembers ).ToArray(), new bool[players * stretch]);
		for ( var from = 0; from <= longest; from += stretch )
		{
			// The last stretch has one more look in it, to see how things stood when it was cut off
			var steps = Math.Min( stretch, longest + 1 - from );
			for ( var p = 0; p < players; p++ )
			{
				var (start, mine) = (all.Starts[first + p], all.Steps[first + p]);
				if ( from < mine ) Array.Copy( memory, p * remembers, recalled, (all.FirstStretch[first + p] + from / stretch) * remembers, remembers );
				for ( var t = 0; t < steps; t++ )
				{
					// Anybody who's finished already waits for the rest
					var (n, row) = (t * players + p, start + Math.Min( from + t, mine ));
					fresh[n] = from + t <= mine && all.Fresh[row];
					all.Seen.AsSpan( row * inputs, inputs ).CopyTo( k.Policy.Input.AsSpan( n * inputs, inputs ) );
				}
			}
			if ( remembers > 0 ) policy.Forward( k.Policy, players, steps, memory, fresh );
			value.Forward( k.Value, players * steps );
			for ( var n = 0; n < players * steps; n++ )
			{
				var (p, at) = (first + n % players, from + n / players);
				if ( at <= all.Steps[p] ) all.Values[all.Starts[p] + at] = k.Value.Output[n];
			}
			for ( var p = 0; p < players && remembers > 0; p++ ) k.Policy.Remembered( (steps - 1) * players + p, memory.AsSpan( p * remembers, remembers ) );
		}
	}

	public void Learn( ReadOnlySpan<Piece> batch, Aim aim )
	{
		var (pieces, count) = (batch.ToArray(), 0);
		foreach ( var p in pieces ) count += p.Steps;
		var (side, share) = (Math.Max( 1, Together( pieces.Length * along ) / along ), 1f / count);
		crew.Run( (pieces.Length + side - 1) / side, ( w, n ) => Learn( team[w], pieces.AsSpan( n * side, Math.Min( side, pieces.Length - n * side ) ), share, aim ) );
		ppo.Peek?.Invoke( nets.Select( n => n.Tapes.Select( t => t.Gradient ).Aggregate( new float[n.Net.Parameters.Length], ( a, b ) => a.Zip( b, ( x, y ) => x + y ).ToArray() ) ).ToArray() );
		Step( aim.Rate );
	}

	/// <summary>Change the networks by what every worker has found. Every slice of every network is a job of its own.</summary>
	void Step( float rate )
	{
		// Whoever didn't get round to anything has nothing to add
		var used = nets.Select( n => n.Tapes.Where( ( t, w ) => w == 0 || t.HasGradient ).ToArray() ).ToArray();
		foreach ( var t in used.SelectMany( t => t ) ) t.HasGradient = false;
		crew.Run( slices.Length, ( _, n ) => lengths[n] = nets[slices[n].Net].Net.SumSlice( used[slices[n].Net], slices[n].Slice ) );
		var whole = new double[nets.Length];
		for ( var n = 0; n < slices.Length; n++ ) whole[slices[n].Net] += lengths[n];
		foreach ( var n in nets ) n.Net.BeginStep();
		crew.Run( slices.Length, ( _, n ) => nets[slices[n].Net].Net.StepSlice( used[slices[n].Net][0], slices[n].Slice, rate * nets[slices[n].Net].Pace, whole[slices[n].Net], 0.5f ) );
		crew.Run( packs.Length, ( _, n ) => nets[packs[n].Net].Net.Pack( packs[n].Slice ) );
	}

	public Findings Finish()
	{
		double Total( Func<Worker, double> what ) => team.Sum( what );
		return Findings.From( Total( k => k.Count ), Total( k => k.Entropy ), Total( k => k.ValueLoss ), Total( k => k.Returns ), Total( k => k.Squares ), Total( k => k.Moved ) );
	}

	/// <summary>Go over some stretches of what players did, side by side, to see how the networks should have been different.</summary>
	void Learn( Worker k, ReadOnlySpan<Piece> pieces, float share, Aim aim )
	{
		var (side, count, remembers) = (pieces.Length, pieces.Length * along, kind.Remembers);
		Span<int> block = stackalloc int[count];
		var (fresh, start) = (new bool[count], new float[side * remembers]);
		for ( var n = 0; n < count; n++ )
		{
			// Everybody's first step, then everybody's second. -1 for the ones after somebody's stretch has run out
			var (piece, t) = (pieces[n % side], n / side);
			var row = block[n] = t < piece.Steps ? piece.From + t : -1;
			if ( t == 0 ) Array.Copy( recalled, piece.Stretch * remembers, start, n * remembers, remembers );
			var to = k.Policy.Input.AsSpan( n * inputs, inputs );
			if ( row < 0 ) to.Clear();
			else all.Seen.AsSpan( row * inputs, inputs ).CopyTo( to );
			fresh[n] = row >= 0 && all.Fresh[row];
		}
		policy.Forward( k.Policy, side, along, start, fresh );
		value.Forward( k.Value, count );
		Correct( k, block, share, aim );
		policy.Backward( k.Policy, side, along, fresh );
		value.Backward( k.Value, count );
	}

	/// <summary>Work out how each score and each guess of how good things were should have been different.</summary>
	void Correct( Worker k, ReadOnlySpan<int> block, float share, Aim aim )
	{
		Span<float> p = stackalloc float[actions], logs = stackalloc float[actions], entropies = stackalloc float[groups.Length];
		for ( var n = 0; n < block.Length; n++ )
		{
			var error = k.Policy.OutputError.AsSpan( n * actions, actions );
			var i = block[n];
			error.Clear();
			k.Value.OutputError[n] = 0f;
			if ( i < 0 ) continue;
			var choices = all.Choices.AsSpan( i * groups.Length, groups.Length );

			// How likely every option is. All the groups at once, because most are too small to be worth going through four at a time
			k.Policy.Output.AsSpan( n * actions, actions ).CopyTo( logs );
			for ( var g = 0; g < groups.Length; g++ )
			{
				var (part, best) = (groupStart[g], float.MinValue);
				for ( var o = part; o < part + groups[g]; o++ ) best = MathF.Max( best, logs[o] );
				for ( var o = part; o < part + groups[g]; o++ ) logs[o] -= best;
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
			var advantage = (all.Advantages[i] - aim.Average) / aim.Deviation;
			var ratio = MathF.Exp( Math.Clamp( now - all.LogChances[i], -10f, 10f ) );
			var push = (advantage > 0f ? ratio > 1f + Clip : ratio < 1f - Clip) ? 0f : -advantage * ratio;
			for ( var g = 0; g < groups.Length; g++ )
			{
				// d(entropy)/d(score) = -p (log p + entropy)
				for ( var o = groupStart[g]; o < groupStart[g] + groups[g]; o++ )
					error[o] = p[o] * (aim.Exploration * (logs[o] + entropies[g]) - push) * share;
				error[groupStart[g] + choices[g]] += push * share;
			}

			var difference = k.Value.Output[n] - all.Returns[i];
			k.Value.OutputError[n] = difference * share;
			k.ValueLoss += difference * difference;
			k.Returns += all.Returns[i];
			k.Squares += all.Returns[i] * all.Returns[i];
			k.Moved += ratio - 1f - MathF.Log( ratio );
			k.Count++;
		}
	}
}
