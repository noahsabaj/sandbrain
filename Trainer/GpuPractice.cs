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

	/// <summary>Everybody plays for so many steps, and then it's worked out how good each of their decisions was. The next time they carry on from there, for as many steps again.</summary>
	/// <returns>How the advantages are spread, for an <see cref="Aim"/>.</returns>
	public (float Average, float Deviation, double Reward) Practise( ICardWorld world, int steps, float patience )
	{
		var (players, each, stretches) = (world.Players, steps + 1, steps / along);
		var rows = (long)players * each;
		if ( steps < 1 || steps % along != 0 ) throw new ArgumentException( $"They go over what they did {along} decisions at a time, so it takes a multiple of that many steps, and not {steps}" );
		if ( players > most ) throw new ArgumentException( $"There's room for {most} players at once, and this world has {players}. Say so to OnCard" );
		if ( all is not null && played != (players, steps, world.Apart) ) throw new ArgumentException( $"It has to be {played.Players} players for {played.Steps} steps each time, and this is {players} for {steps}. Start again with another OnCard" );
		if ( all is null )
		{
			// It's all kept on the card, and everybody has one more row, for how things stand at the end
			(seen, fresh, choices, logChances) = (gpu.Card( rows * inputs * 4 ), gpu.Card( rows ), gpu.Card( rows * groups.Length ), gpu.Card( rows * 4 ));
			(advantages, returns, values, rewards, ended) = (gpu.Card( rows * 4 ), gpu.Card( rows * 4 ), gpu.Card( rows * 4 ), gpu.Card( rows * 4 ), gpu.Card( rows * 4 ));
			(remembered, sums) = (gpu.Card( (long)players * (1 + stretches) * remembers * 4 ), gpu.Back( players * 12L ));
			(all, isJudged, played) = (new Experience { Players = players, Rows = (int)rows, Stretches = players * stretches }, true, (players, steps, world.Apart));
		}
		// A list takes several steps, because it takes a moment to go from one list to the next
		var list = gpu.New();
		for ( var step = 0; step <= steps; step++ )
		{
			See( list, world, step );
			policy.Forward( list, players, 1 );
			Judge( list, players );

			// Note how good it looked, and choose
			list.Run( gpu.Program( ("note", played), 3, Tile, k => Everybody( k, players, ( p, _ ) => k.Store( k.Given( 1 ), p * each + k.Given( 2 ).As( "u32" ), k.Load( t, k.Given( 0 ), p * Tile ).As( "f32" ) ) ) ), (Gpu.Up( players ) / Tile, 1, 1), value.Row( value.Out ), values.Address, (ulong)step );
			if ( step < steps )
			{
				list.Run( gpu.Program( ("choose", played), 7, Tile, k => Choose( k, players, each, world.Apart ) ), (Gpu.Up( players ) / Tile, 1, 1), policy.Row( policy.Out ), choices.Address, logChances.Address, world.Chosen, (ulong)step, ++thoughts, world.Truth );
				list.Wait();
				world.Step( list );
			}
			list.Wait();
			if ( step < steps && (step + 1) % AtOnce != 0 ) continue;
			list.Start();
			list = gpu.New();
		}

		// Work back through what everybody did, to see how much better each decision went than expected: see Ppo.Judge
		list.Run( gpu.Program( ("judge", played, patience), 6, Tile, k =>
		{
			Everybody( k, players, ( p, zero ) =>
			{
				V Get( int which, V n ) => k.Load( "f32", k.Given( which ), p * each + n );
				var (running, next, sum, squares, reward) = (k.Let( zero ), k.Let( Get( 0, k.Const( "u32", steps ) ) ), k.Let( zero ), k.Let( zero ), k.Let( zero ));
				k.Each( steps, 1, n =>
				{
					var at = k.Const( "u32", steps - 1 ) - n;
					var (goes, worth, got) = (1 - Get( 2, at ), Get( 0, at ), Get( 1, at ));
					running.Now = got + goes * next.Now * patience - worth + goes * running.Now * (patience * 0.95);
					next.Now = worth;
					k.Store( k.Given( 3 ), p * each + at, running.Now );
					k.Store( k.Given( 4 ), p * each + at, running.Now + worth );
					sum.Now += running.Now;
					squares.Now += running.Now * running.Now;
					reward.Now += got;
				} );
				foreach ( var (n, x) in new[] { sum, squares, reward }.Index() ) k.Store( k.Given( 5 ), p * 3 + n, x.Now );
			} );
		} ), (Gpu.Up( players ) / Tile, 1, 1), values.Address, rewards.Address, ended.Address, advantages.Address, returns.Address, sums.Address );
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
		var (each, stretches, first, last, starts) = (steps + 1, steps / along, step == 0, step == steps, step % along == 0 && step < steps);
		list.Run( gpu.Program( ("see", played, first, last, starts), 13, Tile, k =>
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
					if ( inputs % 4 == 0 ) k.Store( k.Given( 2 ), row * inputs + i, x );
					else for ( var n = 0; n < 4; n++ ) { var j = n; k.If( i + j < inputs, () => k.Store( k.Given( 2 ), row * inputs + i + j, k.Load( "f32", k.Given( 0 ), (i + j) * apart + p ) ) ); }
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

	/// <summary>One of a few, as likely as their scores say, and how likely that was.</summary>
	internal static (V Which, V Chance) Pick( Kernel k, V[] scores, V luck )
	{
		var best = scores.Aggregate( ( a, b ) => a.Max( b ) );
		var chances = scores.Select( s => (s - best).Exp ).ToArray();
		var total = chances.Aggregate( ( a, b ) => a + b );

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
	void Choose( Kernel k, int players, int each, int apart )
	{
		Everybody( k, players, ( p, zero ) =>
		{
			var (row, now) = (p * each + k.Given( 4 ).As( "u32" ), zero);
			for ( var g = 0; g < groups.Length; g++ )
			{
				if ( g >= ppo.Guess )
				{
					// It isn't something to do. What's kept is what they should have said
					k.Store( k.Given( 1 ), row * groups.Length + g, k.Do( "u32", 109, k.Load( "f32", k.Given( 6 ), k.Const( "u32", (g - ppo.Guess) * apart ) + p ) ).As( "u8" ) );
					continue;
				}
				var scores = Enumerable.Range( groupStart[g], groups[g] ).Select( o => k.Load( t, k.Given( 0 ), p * Gpu.Up( actions ) + o ).As( "f32" ) ).ToArray();
				var (which, chance) = Pick( k, scores, Chance( k, k.Given( 5 ).As( "u32" ) * groups.Length + g, p ) );
				now += chance.Log;
				k.Store( k.Given( 1 ), row * groups.Length + g, which.As( "u8" ) );
				k.Store( k.Given( 3 ), k.Const( "u32", g * apart ) + p, which.As( "f32" ) );
			}
			k.Store( k.Given( 2 ), row, now );
		} );
	}
}

public sealed partial class Ppo
{
	/// <summary>Do everything on the graphics card, for a game that's there too.</summary>
	/// <param name="players">How many there are in the game.</param>
	internal GpuMaths OnCard( int players ) => new( this, new Crew( 1 ), policy, value, players );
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
	readonly int[] groups;
	readonly int inputs, remembers, players, does;
	uint thoughts;

	/// <param name="players">How many it plays for.</param>
	public GpuRival( Gpu gpu, NeuralNet net, int players )
	{
		(this.gpu, this.players, groups, inputs, remembers) = (gpu, players, net.Decides.Lengths, net.Sees.Total, net.Plan.Remembers);
		does = net.Decides.TakeWhile( d => d.Name != "guess" ).Count();
		network = new( gpu, "f16", new Network( net ), Gpu.Up( players ) );
	}

	/// <summary>Look, think and choose, for everybody it plays for.</summary>
	/// <param name="sees">What they see, and whether they start afresh, and where to put what they choose. In all of those, the first of them is this many along.</param>
	/// <param name="apart">How far it is from one kind of number to the next.</param>
	public void Play( Gpu.List list, ulong sees, ulong afresh, ulong chosen, int first, int apart )
	{
		list.Run( gpu.Program( (this, "see"), 6, Tile, k =>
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
		network.Forward( list, players, 1 );
		list.Run( gpu.Program( (this, "choose"), 3, Tile, k => GpuMaths.Everybody( k, players, ( p, _ ) =>
			{
				var (start, all) = (0, groups.Sum());
				foreach ( var (g, size) in groups.Index() )
				{
					// What it guesses is no use to anybody here
					if ( g >= does ) continue;
					var scores = Enumerable.Range( start, size ).Select( o => k.Load( "f16", k.Given( 0 ), p * Gpu.Up( all ) + o ).As( "f32" ) ).ToArray();
					var which = GpuMaths.Pick( k, scores, GpuMaths.Chance( k, k.Given( 2 ).As( "u32" ) * groups.Length + g, p + (double)(1 << 23) ) ).Which;
					k.Store( k.Given( 1 ), p + ((double)g * apart + first), which.As( "f32" ) );
					start += size;
				}
			} ) ), (Gpu.Up( players ) / Tile, 1, 1), network.Row( network.Out ), chosen, ++thoughts );
	}
}
