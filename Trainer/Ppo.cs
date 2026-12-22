using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.Intrinsics;

namespace Sandbrain;

/// <summary>
/// A fast copy of a game for players to learn in. It has a fixed number of places for players, and
/// looks after its own rounds. Each world is only ever used by one thread at a time.
/// </summary>
public interface IWorld
{
	int Places { get; }

	/// <summary>Whether someone in this place needs to make a decision now.</summary>
	bool Playing( int place );

	/// <summary>Write what they can see, starting at <paramref name="start"/>.</summary>
	void Look( int place, float[] output, int start );

	/// <summary>One choice from each group of actions.</summary>
	void Act( int place, ReadOnlySpan<byte> choices );

	/// <summary>Move the game on by one decision.</summary>
	void Step();

	/// <summary>How good or bad the last step was for them.</summary>
	float Reward( int place );

	/// <summary>Their round ended in the last step, so nothing after it is their doing.</summary>
	bool Ended( int place );

	/// <summary>Called after each step, once everything about it has been read. Start new rounds here.</summary>
	void Continue();
}

public sealed class PpoSettings
{
	public int Workers = Math.Min( 16, Environment.ProcessorCount ), Horizon = 32, Epochs = 3, BatchSize = 2048;

	/// <summary>Higher learns faster but less steadily.</summary>
	public float Rate = 0.003f;

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public float Patience = 0.99f;

	/// <summary>How much they're rewarded for trying different things. It fades as training goes on.</summary>
	public float Exploration = 0.02f;
	public double Seconds = 60, ReportEvery = 10;

	/// <summary>Slow down towards the end, to settle on what works. Turn off when there's more training to follow.</summary>
	public bool Fade = true;

	/// <summary>Set this from a progress report to finish early.</summary>
	public bool Stop;
}

/// <summary>How training is going.</summary>
public readonly record struct PpoProgress( double Seconds, long Decisions, double PerSecond, double AverageReward, double Entropy, double ValueLoss, double Playing );

/// <summary>
/// Learns to play a game by playing it, with PPO. Give it many copies of the game's <see cref="IWorld"/>,
/// and it plays them all with one network, on every core. The result loads into <see cref="NeuralNet"/>.
/// </summary>
public sealed partial class Ppo
{
	const int BlockSize = 128;
	const float Lambda = 0.95f, Clip = 0.2f;

	public int[] PolicySizes { get; }

	/// <summary>How many numbers the players can remember from one decision to the next.</summary>
	public int Memory { get; }

	readonly int inputs, actions;
	readonly int[] groups, groupStart;
	readonly Network policy, value;
	Rng rng;

	/// <param name="groups">How many options each decision has, for each decision made at once.</param>
	/// <param name="habits">How likely each option is before anything's been learned, group after group. Equal if it's null.</param>
	/// <param name="foresee">Have them learn to predict what they'll see next, which teaches their memory what's worth keeping.</param>
	/// <param name="wonders">How many things they're to work out that they can't see. See <see cref="Fragment.Wondered"/>.</param>
	/// <param name="memory">How many numbers they can remember. It works with <see cref="Study"/>, but not with <see cref="Run"/>.</param>
	public Ppo( int inputs, int[] groups, int[] hidden, ulong seed, float[] habits = null, int memory = 0, bool foresee = false, int wonders = 0 )
	{
		(Memory, Wonders) = (memory, wonders);
		if ( (foresee || wonders > 0) && memory == 0 )
			throw new ArgumentException( "Only players with a memory can look ahead" );
		this.inputs = inputs;
		this.groups = groups;
		groupStart = new int[groups.Length];
		for ( var g = 1; g < groups.Length; g++ )
			groupStart[g] = groupStart[g - 1] + groups[g - 1];
		actions = groups.Sum();
		rng = new Rng( seed );
		PolicySizes = [inputs, .. hidden, actions];
		policy = new Network( PolicySizes, ref rng, 0.01f, memory );
		// How good things are is judged from what they remember as well as what they see
		value = new Network( [inputs + memory, .. hidden, 1], ref rng, 1f );
		if ( foresee || wonders > 0 )
			foresight = new Network( ForesightSizes = [hidden[^1] + memory + actions, hidden[0], inputs + wonders], ref rng, 0.1f );

		// The last numbers in the network are the last layer's biases, one for each option
		if ( habits is null )
			return;
		if ( habits.Length != actions )
			throw new ArgumentException( $"There are {actions} options but {habits.Length} habits" );
		for ( var a = 0; a < actions; a++ )
			policy.Parameters[^(actions - a)] = MathF.Log( MathF.Max( habits[a], 1e-4f ) );
		policy.Changed();
	}

	/// <summary>The network that plays, ready for NeuralNet.</summary>
	public float[] Policy => policy.Parameters;

	/// <summary>Decisions to learn from, and how each turned out.</summary>
	sealed class Experience
	{
		public readonly float[] Seen, LogChances, Values, Rewards, Advantages, Returns;
		public readonly byte[] Choices;
		public readonly bool[] Used, Ended;
		public readonly int[] Order;

		public Experience( int size, int inputs, int kinds )
		{
			Seen = new float[(long)size * inputs];
			Choices = new byte[size * kinds];
			(Used, Ended, Order) = (new bool[size], new bool[size], new int[size]);
			(LogChances, Values, Rewards, Advantages, Returns) = (new float[size], new float[size], new float[size], new float[size], new float[size]);
		}
	}

	sealed class Worker
	{
		public Rng Rng;
		public Network.Tape Policy, Value, Foresight;
		public double ValueLoss, Entropy, Reward, Missed, Changed, WonderMissed, WonderSpread;
		public int Count, Rounds;
		public readonly int[] Batch = new int[BlockSize];
	}

	/// <summary>Train for a while. Can be called again to carry on, with the same worlds or changed ones.</summary>
	public void Run( IWorld[] worlds, PpoSettings s, Action<PpoProgress> report )
	{
		if ( Memory > 0 )
			throw new NotSupportedException( "Players with a memory have to learn with Study" );
		if ( s.BatchSize % BlockSize != 0 )
			throw new ArgumentException( $"The batch size must be a multiple of {BlockSize}" );

		var places = worlds[0].Places;
		var perJob = Math.Max( 1, Math.Min( BlockSize / places, 16 ) );
		var jobs = (worlds.Length + perJob - 1) / perJob;
		var size = worlds.Length * places * s.Horizon;
		var kinds = groups.Length;
		var all = new Experience( size, inputs, kinds );
		var (seen, choices, used, ended, logp, values, rewards) = (all.Seen, all.Choices, all.Used, all.Ended, all.LogChances, all.Values, all.Rewards);

		using var crew = new Crew( s.Workers );
		var team = new Team( this, s.Workers );
		var workers = team.Workers;

		long total = 0;
		var playingTime = 0.0;
		var clock = Stopwatch.StartNew();
		var nextReport = s.ReportEvery;

		while ( true )
		{
			var progress = s.Fade ? (float)Math.Min( 1.0, clock.Elapsed.TotalSeconds / s.Seconds ) : 0f;
			var rate = s.Rate * MathF.Max( 0.05f, 1f - progress );
			var exploration = s.Exploration * MathF.Max( 0.1f, 1f - progress );

			var began = clock.Elapsed.TotalSeconds;
			crew.Run( jobs, ( w, job ) => Play( workers[w], worlds, job * perJob, Math.Min( worlds.Length, (job + 1) * perJob ) ) );

			playingTime += clock.Elapsed.TotalSeconds - began;

			total += Improve( crew, team, all, size, s, rate, exploration );

			var done = clock.Elapsed.TotalSeconds >= s.Seconds || s.Stop;
			if ( clock.Elapsed.TotalSeconds < nextReport && !done )
				continue;

			nextReport = clock.Elapsed.TotalSeconds + s.ReportEvery;
			if ( !policy.Parameters.All( float.IsFinite ) || !value.Parameters.All( float.IsFinite ) )
				throw new Exception( "Training broke down: the network's weights are no longer numbers. Try a lower rate." );
			double learned = Math.Max( 1, workers.Sum( x => (double)x.Count ) );
			report?.Invoke( new PpoProgress( clock.Elapsed.TotalSeconds, total, total / clock.Elapsed.TotalSeconds,
				workers.Sum( x => x.Reward ) / Math.Max( 1, workers.Sum( x => x.Rounds ) ), workers.Sum( x => x.Entropy ) / learned, workers.Sum( x => x.ValueLoss ) / learned, playingTime / clock.Elapsed.TotalSeconds ) );
			foreach ( var k in workers ) { k.Reward = k.ValueLoss = k.Entropy = 0; k.Rounds = k.Count = 0; }
			if ( done || s.Stop )
				return;
		}

		void Play( Worker k, IWorld[] games, int firstWorld, int lastWorld )
		{
			Span<float> p = stackalloc float[actions];
			Span<float> next = stackalloc float[(lastWorld - firstWorld) * places];
			var firstPlace = firstWorld * places;

			for ( var t = 0; t <= s.Horizon; t++ )
			{
				var count = 0;
				for ( var world = firstWorld; world < lastWorld; world++ )
				{
					for ( var place = 0; place < places; place++ )
					{
						var line = world * places + place;
						var playing = games[world].Playing( place );
						if ( t < s.Horizon ) used[line * s.Horizon + t] = playing;
						if ( !playing ) continue;
						games[world].Look( place, k.Policy.Input, count * inputs );
						k.Batch[count++] = line;
					}
				}

				Array.Copy( k.Policy.Input, k.Value.Input, count * inputs );
				var worth = value.Forward( k.Value, count );

				// One look past the end, to value the rounds still going
				if ( t == s.Horizon )
				{
					next.Clear();
					for ( var n = 0; n < count; n++ ) next[k.Batch[n] - firstPlace] = worth[n];
					for ( var line = 0; line < next.Length; line++ ) Estimate( all, (firstPlace + line) * s.Horizon, s.Horizon, next[line], s.Patience );
					return;
				}

				var scores = policy.Forward( k.Policy, count );
				for ( var n = 0; n < count; n++ )
				{
					var i = k.Batch[n] * s.Horizon + t;
					var chosen = choices.AsSpan( i * kinds, kinds );
					logp[i] = 0f;
					for ( var g = 0; g < kinds; g++ )
					{
						var chances = p.Slice( groupStart[g], groups[g] );
						Softmax( scores.AsSpan( n * actions + groupStart[g], groups[g] ), chances );
						chosen[g] = (byte)Pick( chances, k.Rng.Float() );
						logp[i] += MathF.Log( chances[chosen[g]] + 1e-10f );
					}
					values[i] = worth[n];
					Array.Copy( k.Policy.Input, n * inputs, seen, (long)i * inputs, inputs );
					games[k.Batch[n] / places].Act( k.Batch[n] % places, chosen );
				}

				for ( var world = firstWorld; world < lastWorld; world++ ) games[world].Step();
				for ( var n = 0; n < count; n++ )
				{
					var i = k.Batch[n] * s.Horizon + t;
					var world = games[k.Batch[n] / places];
					rewards[i] = world.Reward( k.Batch[n] % places );
					ended[i] = world.Ended( k.Batch[n] % places );
					k.Reward += rewards[i];
					if ( ended[i] ) k.Rounds++;
				}
				for ( var world = firstWorld; world < lastWorld; world++ ) games[world].Continue();
			}
		}
	}

	/// <summary>Working space for each thread.</summary>
	sealed class Team
	{
		public readonly Worker[] Workers;
		public readonly Network.Tape[] PolicyTapes, ValueTapes;

		/// <summary>Each network, with every worker's tape for it and how fast it learns.</summary>
		public readonly (Network Net, Network.Tape[] Tapes, double[] Lengths, float Pace)[] Nets;

		public Team( Ppo ppo, int size )
		{
			var seed = ppo.rng.Next();
			Workers = Enumerable.Range( 0, size ).Select( w => new Worker
			{
				Rng = new Rng( seed + (ulong)w ),
				Policy = new Network.Tape( ppo.policy, ppo.Memory > 0 ? TogetherSize : BlockSize ),
				Value = new Network.Tape( ppo.value, ppo.Memory > 0 ? TogetherSize : BlockSize ),
				Foresight = ppo.foresight is null ? null : new Network.Tape( ppo.foresight, TogetherSize )
			} ).ToArray();
			PolicyTapes = Workers.Select( x => x.Policy ).ToArray();
			ValueTapes = Workers.Select( x => x.Value ).ToArray();
			Nets = [(ppo.policy, PolicyTapes, new double[ppo.policy.Slices], 1f), (ppo.value, ValueTapes, new double[ppo.value.Slices], 2f)];
			if ( ppo.foresight is { } f ) Nets = [.. Nets, (f, Workers.Select( x => x.Foresight ).ToArray(), new double[f.Slices], 2f)];
		}
	}

	/// <summary>Learn from some experience, going over it a few times. Returns how many decisions were in it.</summary>
	int Improve( Crew crew, Team team, Experience all, int size, PpoSettings s, float rate, float exploration )
	{
		var count = 0;
		double mean = 0, square = 0;
		var order = all.Order;
		for ( var i = 0; i < size; i++ )
		{
			if ( !all.Used[i] ) continue;
			order[count++] = i;
			mean += all.Advantages[i]; square += all.Advantages[i] * (double)all.Advantages[i];
		}
		mean /= count;
		var average = (float)mean;
		var deviation = (float)Math.Sqrt( Math.Max( 0, square / count - mean * mean ) ) + 1e-6f;

		for ( var epoch = 0; epoch < s.Epochs; epoch++ )
		{
			for ( var i = count - 1; i > 0; i-- ) { var j = (int)(((rng.Next() >> 32) * (ulong)(i + 1)) >> 32); (order[i], order[j]) = (order[j], order[i]); }
			for ( var start = 0; start + s.BatchSize <= count; start += s.BatchSize )
			{
				var from = start;
				crew.Run( s.BatchSize / BlockSize, ( w, block ) => Learn( team.Workers[w], all, order.AsSpan( from + block * BlockSize, BlockSize ), s.BatchSize, average, deviation, exploration ) );
				Step( crew, team, rate );
			}
		}
		return count;
	}

	/// <summary>Change the networks by what every worker has found.</summary>
	void Step( Crew crew, Team team, float rate )
	{
		// Every slice of every network is a job of its own
		(int Net, int Slice) Find( int n )
		{
			var net = 0;
			while ( n >= team.Nets[net].Net.Slices ) n -= team.Nets[net++].Net.Slices;
			return (net, n);
		}
		var slices = team.Nets.Sum( x => x.Net.Slices );
		crew.Run( slices, ( _, n ) =>
		{
			var (net, slice) = Find( n );
			team.Nets[net].Lengths[slice] = team.Nets[net].Net.SumSlice( team.Nets[net].Tapes, slice );
		} );
		var lengths = team.Nets.Select( x => x.Lengths.Sum() ).ToArray();
		foreach ( var x in team.Nets ) x.Net.BeginStep();
		crew.Run( slices, ( _, n ) =>
		{
			var (net, slice) = Find( n );
			team.Nets[net].Net.StepSlice( team.Nets[net].Tapes, slice, rate * team.Nets[net].Pace, lengths[net], 0.5f );
		} );
		foreach ( var x in team.Nets ) x.Net.Changed();
	}

	// Work backwards through one place's decisions to see how much better each went than expected
	static void Estimate( Experience all, int start, int steps, float next, float patience )
	{
		var running = 0f;
		for ( var i = start + steps - 1; i >= start; i-- )
		{
			if ( !all.Used[i] ) { next = running = 0f; continue; }
			if ( all.Ended[i] ) next = running = 0f;
			running = all.Rewards[i] + patience * next - all.Values[i] + patience * Lambda * running;
			all.Advantages[i] = running;
			all.Returns[i] = running + all.Values[i];
			next = all.Values[i];
		}
	}

	void Learn( Worker k, Experience all, ReadOnlySpan<int> block, int batchSize, float average, float deviation, float exploration )
	{
		for ( var n = 0; n < block.Length; n++ )
			Array.Copy( all.Seen, (long)block[n] * inputs, k.Policy.Input, n * inputs, inputs );
		Array.Copy( k.Policy.Input, k.Value.Input, block.Length * inputs );

		policy.Forward( k.Policy, block.Length );
		value.Forward( k.Value, block.Length );
		Correct( k, all, block, 1f / batchSize, average, deviation, exploration );
		policy.Backward( k.Policy, block.Length );
		value.Backward( k.Value, block.Length );
	}

	/// <summary>Work out how each score and each guess of how good things were should have been different. -1 in the block means nothing's there.</summary>
	void Correct( Worker k, Experience all, ReadOnlySpan<int> block, float scale, float average, float deviation, float exploration )
	{
		var (scores, worth) = (k.Policy.Output, k.Value.Output);
		Span<float> p = stackalloc float[actions];
		Span<float> totals = stackalloc float[groups.Length];
		Span<float> entropies = stackalloc float[groups.Length];

		for ( var n = 0; n < block.Length; n++ )
		{
			var i = block[n];
			if ( i < 0 )
			{
				k.Policy.OutputError.AsSpan( n * actions, actions ).Clear();
				k.Value.OutputError[n] = 0f;
				continue;
			}
			k.Count++;
			var mine = scores.AsSpan( n * actions, actions );
			var error = k.Policy.OutputError.AsSpan( n * actions, actions );
			var now = 0f;
			for ( var g = 0; g < groups.Length; g++ )
			{
				var part = mine.Slice( groupStart[g], groups[g] );
				var chances = p.Slice( groupStart[g], groups[g] );
				totals[g] = Softmax( part, chances );
				entropies[g] = 0f;
				for ( var o = 0; o < part.Length; o++ ) entropies[g] -= chances[o] * (part[o] - totals[g]);
				now += part[all.Choices[i * groups.Length + g]] - totals[g];
			}

			var advantage = (all.Advantages[i] - average) / deviation;
			var ratio = MathF.Exp( Math.Clamp( now - all.LogChances[i], -10f, 10f ) );
			var clipped = advantage > 0f ? ratio > 1f + Clip : ratio < 1f - Clip;
			var push = clipped ? 0f : -advantage * ratio;

			for ( var g = 0; g < groups.Length; g++ )
			{
				for ( var o = groupStart[g]; o < groupStart[g] + groups[g]; o++ )
				{
					// d(entropy)/d(score) = -p (log p + entropy)
					var entropy = exploration * p[o] * (mine[o] - totals[g] + entropies[g]);
					error[o] = (entropy - push * p[o]) * scale;
				}
				error[groupStart[g] + all.Choices[i * groups.Length + g]] += push * scale;
				k.Entropy += entropies[g];
			}

			var difference = worth[n] - all.Returns[i];
			k.Value.OutputError[n] = difference * scale;
			k.ValueLoss += difference * difference;
		}
	}

	/// <summary>Turn scores into chances. Returns the log of their total, so log chance = score - total.</summary>
	static float Softmax( ReadOnlySpan<float> scores, Span<float> p )
	{
		var max = float.MinValue;
		foreach ( var s in scores ) max = MathF.Max( max, s );
		var total = 0f;
		var i = 0;
		for ( ; i + 4 <= scores.Length; i += 4 )
		{
			var e = Vector128.Exp( Vector128.Create( scores.Slice( i, 4 ) ) - Vector128.Create( max ) );
			e.CopyTo( p.Slice( i, 4 ) );
			total += Vector128.Sum( e );
		}
		for ( ; i < scores.Length; i++ ) total += p[i] = MathF.Exp( scores[i] - max );
		for ( i = 0; i < scores.Length; i++ ) p[i] /= total;
		return max + MathF.Log( total );
	}

	static int Pick( ReadOnlySpan<float> p, float random )
	{
		for ( var i = 0; i < p.Length; i++ )
			if ( (random -= p[i]) < 0f ) return i;
		return p.Length - 1;
	}
}
