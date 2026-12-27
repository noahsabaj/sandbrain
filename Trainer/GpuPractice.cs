using System;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

/// <summary>
/// A game that's played on the graphics card, by any number of players at once. Nothing about it has to come back here while they practise. Everything's
/// in rows of f32: number n of player p is n * Apart + p along.
/// </summary>
interface ICardWorld
{
	int Players { get; }
	int Apart { get; }

	/// <summary>Where to find what they see, and whether it's 1 for somebody who starts afresh. What they chose is left there for it, one kind of choice after another.</summary>
	ulong Sees { get; }
	ulong Afresh { get; }
	ulong Chosen { get; }

	/// <summary>If they also have to guess something, which only the world knows: which answer is right for each player, one kind of guess after another. See <see cref="Ppo.Guess"/>.</summary>
	ulong Truth => 0;

	/// <summary>Optional per-group validity bits in the same layout as Chosen. Zero excludes a head from both PPO probabilities and its gradients.</summary>
	ulong Enabled => 0;

	/// <summary>What the last step was worth to each of them, and 1 if it was the end of something.</summary>
	ulong Rewards { get; }
	ulong Ended { get; }

	/// <summary>Everybody does what they chose, and sees what came of it. Whatever it reads after writing it needs a Wait in between, but not at the start or the end.</summary>
	void Step( Gpu.List list );
}

/// <summary>Practising on the card. It leaves everything where <see cref="Learn"/> looks for it, so that never has to go anywhere either.</summary>
sealed partial class GpuMaths
{
	public Gpu Card => gpu;

	/// <summary>How many steps the card is given at once.</summary>
	const int AtOnce = 8;

	Gpu.Memory rewards, ended, sums;
	(int Players, int Steps, int Apart) played;
	uint thoughts;

	// Each player has Steps + 1 rows. The final row is for the bootstrap only.
	internal int Players => played.Players;
	internal int Steps => played.Steps;
	internal int Width => inputs;
	internal int MemorySize => remembers;
	internal ulong PayAddress => rewards.Address;
	internal ulong TerminalAddress => ended.Address;

	/// <summary>Only borrow after completion. A unified memory view expires on the next write
	/// or when the card is disposed. A discrete card returns a copy.</summary>
	internal Span<T> Borrow<T>( Gpu.Memory memory ) where T : unmanaged =>
		gpu is Metal && memory.At != 0 ? memory.As<T>() : gpu.Fetch<T>( memory ).AsSpan();
	internal Span<float> Pay => Borrow<float>( rewards );
	internal ReadOnlySpan<float> Terminals => Borrow<float>( ended );
	internal void CommitPay( ReadOnlySpan<float> data )
	{
		if ( data.Length != rewards.Bytes / 4 ) throw new ArgumentException( "Expected one reward per rollout row." );
		if ( gpu is Metal && rewards.At != 0 ) data.CopyTo( rewards.As<float>() );
		else gpu.Send<float>( data, rewards );
	}

	/// <summary>Optional reward shaping after the rollout has finished on device, before advantages are calculated.</summary>
	internal Action<GpuMaths> BeforeReturns { get; set; }
	/// <summary>As above, but enqueue the work after collection and before GAE with no host round trip.</summary>
	internal Action<GpuMaths, Gpu.List> OnRollout { get; set; }

	/// <summary>Adjacent replications can use common random numbers for paired interventions. One means independent draws.</summary>
	internal int DrawGroup { get; set; } = 1;
	/// <summary>Optional per-row flag for independent actions during a paired intervention.</summary>
	internal Func<ulong> IndependentDraws { get; set; }

	// Optional per-lane inverse temperature for offline counterfactual samples.
	// The same buffer used to mark independent draws supplies their scale.
	internal bool ScaleForks { get; set; }
	// A frozen fork export consumes just the initial observation. Policy inputs,
	// memory transitions, random draws and the optimizer path stay unchanged.
	bool originsOnly;
	internal void KeepOrigins()
	{
		if(!sampling || all!=null)throw new InvalidOperationException("Set before frozen collection.");
		originsOnly=true;
	}

	/// <summary>Optional extra actor credit per transition. Does not enter the critic, the next segment, or reported game rewards.</summary>
	internal ulong PolicyBonus { get; set; }

	/// <summary>Optional discounted continuation at a segment end if the episode itself is still live.
	/// The boundary cuts the trace, but the last action can earn part of the next segment's initial value.</summary>
	internal float Continuation { get; set; }
	internal double Trace { get; set; } = Ppo.Lambda;
	/// <summary>Keep pre-decision recurrent states at stretch starts when collecting dynamics samples.</summary>
	bool saveContexts;
	internal bool SaveContexts
	{
		get => saveContexts;
		set
		{
			if ( originsOnly && !value || all is not null && value != saveContexts )
				throw new InvalidOperationException( "Set the context layout before collection." );
			saveContexts = value;
		}
	}

	/// <summary>Write a part of a program that's done once for every player: which one it is, and a 0 to start from.</summary>
	internal static void Everybody( Kernel k, int players, Action<V, V> what )
	{
		var p = k.Group( 0 ) * Tile + k.Index;
		k.If( p < players, () => what( p, k.Const( "f32", 0 ) ) );
	}

	/// <summary>The same as Lanes.Chance in a game: a number from 0 up to 1 that depends on two others.</summary>
	internal static V Chance( Kernel k, V a, V b )
	{
		V Mixed( V h, uint by ) => k.Do( "u32", 198, h, k.Do( "u32", 194, h, k.Const( "u32", by ) ) );
		var h = k.Do( "u32", 198, a * 0x9E3779B1u, b * 0x85EBCA77u );
		h = Mixed( Mixed( h, 16 ) * 0x85EBCA6Bu, 13 ) * 0xC2B2AE35u;
		return k.Do( "u32", 194, Mixed( h, 16 ), k.Const( "u32", 8 ) ).As( "f32" ) * (1.0 / (1 << 24));
	}

	/// <summary>Use the trainer's effective unroll length. A network without memory has one
	/// decision per piece, even if the caller requested longer stretches for recurrent models.</summary>
	internal Piece[] RolloutPieces( int players, int steps )
	{
		if ( players < 1 || players > most || steps < 1 || steps % along != 0 )
			throw new ArgumentException( $"Expected complete stretches of {along} for at most {most} players." );
		var pieces = new Piece[checked(players * (steps / along))];
		int cursor = 0;
		for ( int p = 0; p < players; p++ )
			for ( int at = 0; at < steps; at += along )
			{
				pieces[cursor] = new Piece( checked(p * (steps + 1) + at), along, cursor );
				cursor++;
			}
		return pieces;
	}

	/// <summary>For frozen data collection, keep actions, observations, values and boundaries without allocating optimizer or return buffers.</summary>
	internal void Collect( ICardWorld world, int steps )
	{
		if ( !sampling ) throw new InvalidOperationException( "Use a sampling-only rollout." );
		Rollout( world, steps );
		gpu.Wait();
	}

	void Rollout( ICardWorld world, int steps )
	{
		if ( ScaleForks && !sampling ) throw new InvalidOperationException( "Fork temperature is restricted to frozen sampling." );
		if ( DrawGroup < 1 || !double.IsFinite( Trace ) || Trace is < 0 or > 1 || !float.IsFinite( Continuation ) || Continuation is < 0 or > 1 )
			throw new ArgumentOutOfRangeException( "Invalid group size, trace or continuation." );
		var (players, each, stretches) = (world.Players, checked(steps + 1), steps / along);
		if ( players < 1 || world.Apart < players ) throw new ArgumentException( "Expected positive player count and one column per player." );
		var rows = checked(players * each);
		if ( (long)rows * Math.Max( inputs, groups.Length ) > int.MaxValue )
			throw new ArgumentException( "Rollout exceeds addressable rows." );
		if ( steps < 1 || steps % along != 0 ) throw new ArgumentException( $"They go over what they did {along} decisions at a time, so it takes a multiple of that many steps, and not {steps}" );
		if ( players > most ) throw new ArgumentException( $"There's room for {most} players at once, and this world has {players}. Say so to OnCard" );
		if ( all is not null && played != (players, steps, world.Apart) ) throw new ArgumentException( $"It has to be {played.Players} players for {played.Steps} steps each time, and this is {players} for {steps}. Start again with another OnCard" );
		if ( all is null )
		{
			// It's all kept on the card, and everybody has one more row, for how things stand at the end
			(seen, fresh, choices, logChances) = (gpu.Card( (long)(originsOnly ? players : rows) * inputs * 4 ), gpu.Card( rows ), gpu.Card( (long)rows * groups.Length ), sampling ? default : gpu.Card( (long)rows * 4 ));
			(values, rewards, ended) = (gpu.Card( (long)rows * 4 ), gpu.Card( (long)rows * 4 ), gpu.Card( (long)rows * 4 ));
			remembered = gpu.Card( (long)players * (sampling && !SaveContexts ? 1 : 1 + stretches) * remembers * 4 );
			if ( !sampling ) (advantages, returns, sums) = (gpu.Card( (long)rows * 4 ), gpu.Card( (long)rows * 4 ), gpu.Back( players * 12L ));
			if ( reference is not null )
			{
				observer = new GpuRival( gpu, reference, players, retention.Length );
				expected = gpu.Card( checked((long)rows * retained * 2) );
			}
			(all, isJudged, played) = (new Experience { Players = players, Rows = rows, Stretches = players * stretches }, true, (players, steps, world.Apart));
		}
		// A list takes several steps, because it takes a moment to go from one list to the next
		var list = gpu.New();
		for ( var step = 0; step <= steps; step++ )
		{
			See( list, world, step );
			policy.Forward( list, players, 1 );
			value.Forward( list, players, 1 );

			// Note how good it looked, and choose
			list.Run( gpu.Program( ("note", played), 3, Tile, k => Everybody( k, players, ( p, _ ) => k.Store( k.Given( 1 ), p * each + k.Given( 2 ).As( "u32" ), k.Load( t, k.Given( 0 ), p * Tile ).As( "f32" ) ) ) ), (Gpu.Up( players ) / Tile, 1, 1), value.Row( value.Out ), values.Address, (ulong)step );
			if ( step < steps )
			{
				if ( observer is not null ) Observe( list, world, step );
				var separate = IndependentDraws?.Invoke() ?? 0;
				list.Run( gpu.Program( ("choose", played, world.Enabled != 0, DrawGroup, separate != 0, ScaleForks), 9, Tile, k => Choose( k, players, each, world.Apart, world.Enabled != 0, separate != 0 ) ), (Gpu.Up( players ) / Tile, 1, 1), policy.Row( policy.Out ), choices.Address, logChances.Address, world.Chosen, (ulong)step, ++thoughts, world.Truth, world.Enabled, separate );
				list.Wait();
				world.Step( list );
			}
			list.Wait();
			if ( step < steps && (step + 1) % AtOnce != 0 ) continue;
			if ( step == steps && Continuation > 0 ) ContinueSegments( list, players, steps );
			list.Start();
			if ( step < steps ) list = gpu.New();
		}
	}

	void ContinueSegments( Gpu.List list, int players, int steps )
	{
		int rows = checked(players * steps);
		list.Wait().Run( gpu.Program( ("continue", played), 5, Tile, k => Everybody( k, rows, ( i, zero ) =>
		{
			var row = i + i / steps;
			var next = row + 1;
			k.If( (k.Load( "f32", k.Given( 0 ), row ) > 0) & k.Load( "u8", k.Given( 1 ), next ).As( "u32" ).Is( 0 ), () =>
			{
				var v = k.Load( "f32", k.Given( 2 ), next );
				var r = k.Load( "f32", k.Given( 3 ), row );
				k.Store( k.Given( 3 ), row, r + k.Number( 4 ) * v );
			} );
		} ) ), (Gpu.Up( rows ) / Tile, 1, 1), ended.Address, fresh.Address, values.Address, rewards.Address, Gpu.Number( Continuation ) );
	}

	/// <summary>Everybody plays for so many steps, and then it's worked out how good each of their decisions was. The next time they carry on from there, for as many steps again.</summary>
	/// <returns>How the advantages are spread, for an <see cref="Aim"/>.</returns>
	public (float Average, float Deviation, double Reward) Practise( ICardWorld world, int steps, float patience )
	{
		if ( sampling ) throw new InvalidOperationException( "Sampling only" );
		Rollout( world, steps );
		var (players, each) = (world.Players, steps + 1);
		var list = gpu.New();
		if ( BeforeReturns is not null ) { gpu.Wait(); BeforeReturns( this ); }
		if ( OnRollout is not null ) { OnRollout( this, list ); list.Wait(); }
		// Work back through what everybody did, to see how much better each decision went than expected: see Ppo.Judge
		list.Run( gpu.Program( ("judge", played, patience, PolicyBonus != 0, Trace), 7, Tile, k =>
		{
			Everybody( k, players, ( p, zero ) =>
			{
				V Get( int which, V n ) => k.Read( which, p * each + n );
				var (running, next, sum, squares, reward) = (k.Let( zero ), k.Let( Get( 0, k.Const( "u32", steps ) ) ), k.Let( zero ), k.Let( zero ), k.Let( zero ));
				k.Each( steps, 1, n =>
				{
					var at = k.Const( "u32", steps - 1 ) - n;
					var (goes, worth, got) = (1 - Get( 2, at ), Get( 0, at ), Get( 1, at ));
					running.Now = got + goes * next.Now * patience - worth + goes * running.Now * (patience * Trace);
					next.Now = worth;
					var credit = PolicyBonus == 0 ? running.Now : running.Now + Get( 6, at );
					k.Store( k.Given( 3 ), p * each + at, credit );
					k.Store( k.Given( 4 ), p * each + at, running.Now + worth );
					sum.Now += credit;
					squares.Now += credit * credit;
					reward.Now += got;
				} );
				foreach ( var (n, x) in new[] { sum, squares, reward }.Index() ) k.Store( k.Given( 5 ), p * 3 + n, x.Now );
			} );
		} ), (Gpu.Up( players ) / Tile, 1, 1), values.Address, rewards.Address, ended.Address, advantages.Address, returns.Address, sums.Address, PolicyBonus );
		list.Start();
		gpu.Wait();
		var total = new double[3];
		foreach ( var (i, x) in sums.As<float>()[..(players * 3)].ToArray().Index() ) total[i % 3] += x;
		var (count, average) = ((double)players * steps, total[0] / ((double)players * steps));
		return ((float)average, (float)(Math.Sqrt( Math.Max( total[1] / count - average * average, 0 ) ) + 1e-6), total[2] / count);
	}

	/// <summary>
	/// Before everybody thinks: what came of the last step, what they see now, and what they remember. While they play, that stays where the network keeps
	/// it, and it's only put with everything else for the start of a stretch, or at the end. All of it goes four numbers at a time.
	/// </summary>
	void See( Gpu.List list, ICardWorld world, int step )
	{
		var (players, steps, apart) = played;
		var (each, stretches, first, last, starts) = (steps + 1, steps / along, step == 0, step == steps, (!sampling || SaveContexts) && step % along == 0 && step < steps);
		list.Run( gpu.Program( ("see", played, first, last, starts, originsOnly), 13, Tile, k =>
		{
			var (p, row) = (k.Group( 0 ), k.Group( 0 ) * each + k.Given( 12 ).As( "u32" ));
			V Up( V i ) => (i + k.Index) * 4;
			V Four( Func<int, V> of ) => k.Join( Enumerable.Range( 0, 4 ).Select( of ).ToArray() );
			k.Each( (inputs + 3) / 4, Tile, u =>
			{
				var i = Up( u );
				k.If( i < inputs, () =>
				{
					// There's nothing past the last of them
					var x = Four( n => inputs % 4 == 0 ? k.Load( "f32", k.Given( 0 ), (i + n) * apart + p ) : (i + n < inputs).Or( k.Load( "f32", k.Given( 0 ), (i + n < inputs).Or( i + n, i ) * apart + p ), k.Const( "f32", 0 ) ) );
					if ( !originsOnly || first )
					{
						var offset = (originsOnly ? p : row) * inputs + i;
						if ( inputs % 4 == 0 ) k.Store( k.Given( 2 ), offset, x );
						else for ( var n = 0; n < 4; n++ ) { var j = n; k.If( i + j < inputs, () => k.Store( k.Given( 2 ), offset + j, k.Load( "f32", k.Given( 0 ), (i + j) * apart + p ) ) ); }
					}
					k.Store( k.Given( 4 ), p * Gpu.Up( inputs ) + i, x.As( t ) );
				} );
			} );
			var wide = remembers % 4 == 0 ? 4 : 1;
			if ( remembers > 0 ) k.Each( remembers / wide, Tile, u =>
			{
				var i = (u + k.Index) * wide;
				k.If( i < remembers, () =>
				{
					var had = k.Load( wide == 4 ? Kernel.Four( "f32" ) : "f32", k.Given( first ? 6 : 7 ), first ? p * remembers + i : (p * 2 + 1) * remembers + i );
					k.Store( k.Given( 7 ), p * 2 * remembers + i, had );
					if ( last ) k.Store( k.Given( 6 ), p * remembers + i, had );
					if ( starts ) k.Store( k.Given( 6 ), (p * stretches + k.Given( 12 ).As( "u32" ) / along + players) * remembers + i, had );
				} );
			} );
			k.If( k.Index.Is( 0 ), () =>
			{
				var fresh = k.Load( "f32", k.Given( 1 ), p );
				k.Store( k.Given( 3 ), row, k.Do( "u32", 109, fresh ).As( "u8" ) );
				k.Store( k.Given( 5 ), p, 1 - fresh );
				if ( first ) return;
				k.Store( k.Given( 10 ), row - k.Const( "u32", 1 ), k.Load( "f32", k.Given( 8 ), p ) );
				k.Store( k.Given( 11 ), row - k.Const( "u32", 1 ), k.Load( "f32", k.Given( 9 ), p ) );
			} );
		} ), (players, 1, 1), world.Sees, world.Afresh, seen.Address, fresh.Address, policy.Row( policy.Seen ), policy.Goes.Address, remembered.Address, policy.Remembered.Address,
			world.Rewards, world.Ended, rewards.Address, ended.Address, (ulong)step );
	}

	/// <summary>The best of some scores, how likely each is next to that one, and what those add up to. Each one's chance is its share of that.</summary>
	internal static (V Best, V[] Likely, V Total) Softmax( V[] scores )
	{
		var best = scores.Aggregate( ( a, b ) => a.Max( b ) );
		var likely = scores.Select( s => (s - best).Exp ).ToArray();
		return (best, likely, likely.Aggregate( ( a, b ) => a + b ));
	}

	/// <summary>One of a few, as likely as their scores say, and how likely that was.</summary>
	internal static (V Which, V Chance) Pick( Kernel k, V[] scores, V luck )
	{
		var (_, chances, total) = Softmax( scores );

		// Go along until that much of all the chances has gone by
		var (left, which, chance) = (luck * total, k.Const( "u32", 0 ), chances[0]);
		for ( var o = 1; o < chances.Length; o++ )
		{
			left -= chances[o - 1];
			var further = left > 0;
			(which, chance) = (further.Or( k.Const( "u32", o ), which ), further.Or( chances[o], chance ));
		}
		return (which, chance / total);
	}

	/// <summary>One of each kind of choice for everybody, as likely as the network says.</summary>
	void Choose( Kernel k, int players, int each, int apart, bool mask, bool split )
	{
		Everybody( k, players, ( p, zero ) =>
		{
			var (row, now) = (p * each + k.Given( 4 ).As( "u32" ), zero);
			var stream = p / DrawGroup;
			if ( split ) stream = (k.Load( "f32", k.Given( 8 ), p ) > 0).Or( p + (double)(1 << 21), stream );
			for ( var g = 0; g < groups.Length; g++ )
			{
				if ( g >= ppo.Guess )
				{
					// It isn't something to do. What's kept is what they should have said
					k.Store( k.Given( 1 ), row * groups.Length + g, k.Do( "u32", 109, k.Load( "f32", k.Given( 6 ), k.Const( "u32", (g - ppo.Guess) * apart ) + p ) ).As( "u8" ) );
					continue;
				}
				var scores = Enumerable.Range( groupStart[g], groups[g] ).Select( o => k.Load( t, k.Given( 0 ), p * Gpu.Up( actions ) + o ).As( "f32" ) ).ToArray();
				if ( split && ScaleForks )
				{
					var inverse = k.Load( "f32", k.Given( 8 ), p );
					var scale = (inverse > 0).Or( inverse, k.Const( "f32", 1 ) );
					for ( int index = 0; index < scores.Length; index++ ) scores[index] *= scale;
				}
				var (which, chance) = Pick( k, scores, Chance( k, k.Given( 5 ).As( "u32" ) * groups.Length + g, stream ) );
				var recorded = which;
				if ( mask )
				{
					if ( groups[g] > 255 ) throw new ArgumentException( "Masked choices use a reserved byte." );
					var active = k.Load( "f32", k.Given( 7 ), k.Const( "u32", g * apart ) + p ) > 0;
					if ( !sampling ) now += active.Or( chance.Log, zero );
					recorded = active.Or( which, k.Const( "u32", 255 ) );
				}
				else if ( !sampling ) now += chance.Log;
				k.Store( k.Given( 1 ), row * groups.Length + g, recorded.As( "u8" ) );
				k.Store( k.Given( 3 ), k.Const( "u32", g * apart ) + p, which.As( "f32" ) );
			}
			if ( !sampling ) k.Store( k.Given( 2 ), row, now );
		} );
	}
}

public sealed partial class Ppo
{
	/// <summary>Do everything on the graphics card, for a game that's there too.</summary>
	/// <param name="players">How many there are in the game.</param>
	internal GpuMaths OnCard( int players, bool sampling = false, int workspace = 65536 ) => new( this, new Crew( 1 ), policy, value, players, sampling, workspace );
}

/// <summary>
/// A network that plays on the card, but doesn't learn. A world can have some of these for whoever's learning to play against, such as how it was some
/// time ago. It has a place of its own for every player it does it for.
/// </summary>
sealed class GpuRival
{
	const int Tile = Gpu.Tile;
	readonly Gpu gpu;
	readonly GpuNetwork network;
	readonly NeuralNet shape;
	readonly Network host;
	readonly int[] groups;
	readonly int inputs, remembers, players, does, stride;
	internal int DrawGroup { get; set; } = 1;
	internal (Gpu.Memory State, int Width, int Players) Carry => (network.Remembered, remembers * 2, players);
	uint thoughts;

	/// <param name="players">How many it plays for.</param>
	public GpuRival( Gpu gpu, NeuralNet net, int players )
		: this( gpu, net, players, net.Decides.TakeWhile( d => d.Name != "guess" ).Count() ) { }

	/// <summary>Supply the number of leading action groups explicitly. The older overload retains
	/// the original naming convention for clients that place a prediction called guess at the end.</summary>
	public GpuRival( Gpu gpu, NeuralNet net, int players, int actionGroups )
	{
		(this.gpu, this.players, groups, inputs, remembers) = (gpu, players, net.Decides.Lengths, net.Sees.Total, net.Plan.Remembers);
		if ( players < 1 || actionGroups < 1 || actionGroups > groups.Length )
			throw new ArgumentException( "Expected players and at least one available action group." );
		does = actionGroups;
		var play = does > 0 && net.Plan.made[^1] is { Op: Op.Layer } last && last.Number == net.Plan.made.Count - 1 ? Temporal.Actions( net, does ) : net;
		stride = Gpu.Up( play.Decides.Total );
		shape = play;
		host = new Network( play );
		network = new( gpu, "f16", host, Gpu.Up( players ), inference: true );
	}

	/// <summary>Swap policy parameters between completed rollouts. Keep the device
	/// buffers, compiled programs, state and random streams. The caller supplies
	/// checkpoints of the same lineage with identical inputs and leading controls.</summary>
	internal void Refresh( NeuralNet other )
	{
		var active = other.Decides.Lengths.Length == does ? other : Temporal.Actions( other, does );
		if ( active.Rules != shape.Rules || !active.Sees.SequenceEqual( shape.Sees ) ||
			!active.Decides.SequenceEqual( shape.Decides ) || active.Plan.ToString() != shape.Plan.ToString() ||
			!active.Middle.AsSpan().SequenceEqual( shape.Middle ) || !active.Spread.AsSpan().SequenceEqual( shape.Spread ) )
			throw new ArgumentException( "Keep the same rival architecture, input scale, rules and controls." );
		var parameters = active.GetParameters();
		if ( parameters.Any( x => !float.IsFinite( x ) || MathF.Abs( x ) > 65504f ) )
			throw new ArgumentException( "Weights must be finite in the rival precision." );
		gpu.Wait();
		parameters.CopyTo( host.Parameters, 0 );
		host.Changed();
		network.Set();
	}

	/// <summary>Observe and advance the recurrent state without sampling an action.</summary>
	internal ulong Think( Gpu.List list, ulong sees, ulong afresh, int first, int apart )
	{
		Read( list, sees, afresh, first, apart );
		network.Forward( list, players, 1 );
		return network.Row( network.Out );
	}

	void Read( Gpu.List list, ulong sees, ulong afresh, int first, int apart )
	{
		list.Run( gpu.Program( (this, "see", first, apart), 6, Tile, k =>
		{
			var (p, at) = (k.Group( 0 ), k.Group( 0 ) + (double)first);
			k.Each( inputs, Tile, u =>
			{
				var i = u + k.Index;
				k.If( i < inputs, () => k.Store( k.Given( 2 ), p * Gpu.Up( inputs ) + i, k.Load( "f32", k.Given( 0 ), i * apart + at ).As( "f16" ) ) );
			} );
			if ( remembers > 0 ) k.Each( remembers, Tile, u =>
			{
				var i = u + k.Index;
				k.If( i < remembers, () => k.Store( k.Given( 4 ), p * 2 * remembers + i, k.Load( "f32", k.Given( 4 ), (p * 2 + 1) * remembers + i ) ) );
			} );
			k.If( k.Index.Is( 0 ), () => k.Store( k.Given( 3 ), p, 1 - k.Load( "f32", k.Given( 1 ), at ) ) );
		} ), (players, 1, 1), sees, afresh, network.Row( network.Seen ), network.Goes.Address, network.Remembered.Address, 0 );
	}

	/// <summary>Look, think and choose, for everybody it plays for.</summary>
	/// <param name="sees">What they see, and whether they start afresh, and where to put what they choose. In all of those, the first of them is this many along.</param>
	/// <param name="apart">How far it is from one kind of number to the next.</param>
	public void Play( Gpu.List list, ulong sees, ulong afresh, ulong chosen, int first, int apart )
	{
		Think( list, sees, afresh, first, apart );
		Choose( list, chosen, first, apart );
	}

	/// <summary>Sample the current output after Think. When evaluating multiple roles with
	/// common random numbers, use disjoint stream ranges for the two sides.</summary>
	internal void Choose( Gpu.List list, ulong chosen, int first, int apart, int stream = 1 << 23 )
	{
		if ( stream < 0 || DrawGroup < 1 ) throw new ArgumentOutOfRangeException();
		list.Run( gpu.Program( (this, "choose", DrawGroup, first, apart, stream), 3, Tile, k => GpuMaths.Everybody( k, players, ( p, _ ) =>
			{
				var start = 0;
				foreach ( var (g, size) in groups.Index() )
				{
					// What it guesses is no use to anybody here
					if ( g >= does ) continue;
					var scores = Enumerable.Range( start, size ).Select( o => k.Load( "f16", k.Given( 0 ), p * stride + o ).As( "f32" ) ).ToArray();
					var which = GpuMaths.Pick( k, scores, GpuMaths.Chance( k, k.Given( 2 ).As( "u32" ) * groups.Length + g, p / DrawGroup + (double)stream ) ).Which;
					k.Store( k.Given( 1 ), p + ((double)g * apart + first), which.As( "f32" ) );
					start += size;
				}
			} ) ), (Gpu.Up( players ) / Tile, 1, 1), network.Row( network.Out ), chosen, ++thoughts );
	}

	/// <summary>Independent frozen policies acting on disjoint rows of the same world.
	/// Share only the barriers. Each network keeps its own buffers, memory and random stream.
	/// State and reset buffer addresses must remain valid for the lifetime of the group.</summary>
	internal sealed class Group
	{
		readonly (GpuRival Rival, int First, ulong Afresh)[] members;
		readonly int apart;
		public Group( int stride, params (GpuRival Rival, int First, ulong Afresh)[] players )
		{
			if ( stride < 1 || players is not { Length: > 0 } || players.Any( p => p.Rival == null || p.Afresh == 0 ) )
				throw new ArgumentException( "Supply a nonempty set of policies and reset buffers." );
			apart = stride;
			members = players.OrderBy( p => p.First ).ToArray();
			var end = 0;
			if ( members.Select( p => p.Rival ).Distinct().Count() != members.Length )
				throw new ArgumentException( "A policy cannot share its own state with another member." );
			foreach ( var (rival, first, _) in members )
			{
				if ( rival.gpu != members[0].Rival.gpu || first < end || first > apart - rival.players )
					throw new ArgumentException( "Use disjoint ranges on one device within the world stride." );
				end = first + rival.players;
			}
		}

		/// <summary>The caller waits for the input and for the output just as with Play.</summary>
		public void Play( Gpu.List list, ulong sees, ulong chosen )
		{
			foreach ( var (r, start, reset) in members ) r.Read( list, sees, reset, start, apart );
			list.Wait();
			foreach ( var m in members ) m.Rival.network.One( list, m.Rival.players );
			list.Wait();
			foreach ( var (r, start, _) in members ) r.Choose( list, chosen, start, apart );
		}
	}
}
