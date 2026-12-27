using System;
using System.Collections.Generic;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

/// <summary>
/// Learning, on the graphics card. It does just what <see cref="Processor"/> does, for thousands of decisions at once. Everything that happened is
/// put where the card can see it, and each batch is a table of pieces, with four numbers for each: its first row, how many decisions it is, and up to two places
/// where what's remembered is kept.
/// </summary>
sealed partial class GpuMaths : Maths
{
	const int Tile = Gpu.Tile, Finds = 8;

	/// <summary>
	/// What numbers are kept as. It's 16 bits, for speed, apart from the weights and whatever's added up or remembered. For checking
	/// it can all be 32 bits, by setting SANDBRAIN_EXACT to 1.
	/// </summary>
	readonly string t = Environment.GetEnvironmentVariable( "SANDBRAIN_EXACT" ) == "1" ? "f32" : "f16";
	readonly Gpu gpu = Gpu.Find();
	readonly int most;
	readonly bool sampling;
	readonly GpuNetwork policy, value;

	/// <summary>How many stretches it takes to come out even.</summary>
	readonly int least;

	/// <summary>Everything there is to learn from, just as it is in <see cref="Experience"/>. What's remembered has a place for every player, and then one for every stretch.</summary>
	internal Gpu.Memory seen, fresh, remembered, choices, logChances, advantages, returns, values;
	bool isJudged;

	/// <summary>What was found out about each row, and room for two tables: one for what's being done, and one for what's next.</summary>
	readonly Gpu.Memory found;
	readonly Gpu.Memory[] tables = new Gpu.Memory[2];
	int turn;

	/// <param name="players">How many of them have to be able to think at once, if they practise here.</param>
	public GpuMaths( Ppo ppo, Crew crew, Network policy, Network value, int players = 0, bool sampling = false, int workspace = 65536 ) : base( ppo, crew )
	{
		if ( sampling && players < 1 )
		{
			gpu.Dispose();
			throw new ArgumentOutOfRangeException( nameof( players ) );
		}
		// Memories go a moment at a time, so it takes a lot of stretches side by side to keep the card busy
		this.sampling = sampling;
		for ( least = Tile; least * along % GpuNetwork.Least != 0; least += Tile ) { }
		if ( workspace < 1 || workspace > int.MaxValue / 2 ) { gpu.Dispose(); throw new ArgumentOutOfRangeException( nameof( workspace ) ); }
		// The practice path can process a large minibatch a slice at a time. In particular
		// there is no need for 65,536 copies of a long attention context for a 4K batch.
		most = Gpu.Up( sampling ? players : Math.Max( Math.Max( least * along, players ), workspace ) );
		try
		{
			this.policy = new( gpu, t, policy, most, inference: sampling );
			this.value = new( gpu, t, value, most, this.policy, inference: sampling );
			if ( !sampling ) found = gpu.Card( (long)most * Finds * 4 );
		}
		catch { gpu.Dispose(); throw; }
	}
	public override void Dispose() => gpu.Dispose();

	/// <summary>Put something where the card can see it, with some room to spare if there'll be more.</summary>
	unsafe void Give<T>( ref Gpu.Memory to, T[] from, long count, long room = 0 ) where T : unmanaged
	{
		if ( to.Bytes < Math.Max( count, room ) * sizeof( T ) )
		{
			gpu.Free( to );
			to = gpu.There( Math.Max( count, room ) * sizeof( T ) );
		}
		var (address, part) = (to.At, 1 << 20);
		crew.Run( (int)((count + part - 1) / part), ( _, n ) => from.AsSpan( n * part, (int)Math.Min( part, count - (long)n * part ) ).CopyTo( new Span<T>( (T*)address + (long)n * part, part ) ) );
	}

	/// <summary>Have it do something with a table, and carry on without waiting. It gets on with one while the next is written.</summary>
	void Start( uint[] table, Action<Gpu.List, ulong> what )
	{
		Give( ref tables[turn ^= 1], table, table.Length );
		var list = gpu.New();
		what( list, tables[turn].Address );
		list.Start();
	}

	// --- Going through what happened ---

	/// <summary>Which row of all there is one of these is, and whether there's anything there. If not, it's a row that's safe to look at. Everybody's first moment comes first, and then everybody's second.</summary>
	static (V Row, V IsThere) Find( Kernel k, V pieces, V n, V stretches )
	{
		var (piece, moment) = (n % stretches * 4, n / stretches);
		var isThere = moment < k.Load( "u32", pieces, piece + 1 );
		return (k.Load( "u32", pieces, piece ) + isThere.Or( moment, k.Const( "u32", 0 ) ), isThere);
	}

	/// <summary>Fetch what was seen in some stretches, what was remembered at the start of each, and who started afresh.</summary>
	void Fetch( Gpu.List list, ulong pieces, int stretches, int moments )
	{
		list.Run( gpu.Program( "fetch", 6, Tile, k =>
		{
			var (n, one, zero) = (k.Group( 0 ), k.Const( "f32", 1 ), k.Const( "f32", 0 ));
			var (row, isThere) = Find( k, k.Given( 0 ), n, k.Given( 5 ).As( "u32" ) );
			k.Each( inputs, Tile, u => k.If( u + k.Index < inputs, () => k.Store( k.Given( 3 ), n * Gpu.Up( inputs ) + u + k.Index, isThere.Or( k.Load( "f32", k.Given( 1 ), row * inputs + u + k.Index ), zero ).As( t ) ) ) );
			k.If( k.Index.Is( 0 ), () => k.Store( k.Given( 4 ), n, (isThere & k.Load( "u8", k.Given( 2 ), row ).As( "u32" ).Is( 1 )).Or( zero, one ) ) );
		} ), (stretches * moments, 1, 1), pieces, seen.Address, fresh.Address, policy.Row( policy.Seen ), policy.Goes.Address, (ulong)stretches );
		Remember( list, pieces, 2, stretches, moments, 0, false );
		list.Wait();
	}

	/// <summary>Move what's remembered at some moment from its place, to where the network works from it, or back there.</summary>
	/// <param name="column">Which number in the table says where its place is.</param>
	void Remember( Gpu.List list, ulong pieces, int column, int stretches, int moments, int moment, bool back )
	{
		if ( remembers == 0 ) return;
		list.Run( gpu.Program( ("remember", moments, column, moment, back), 3, Tile, k =>
		{
			var (s, i) = (k.Group( 1 ), k.Group( 0 ) * Tile + k.Index);
			var (ours, theirs) = ((s * (moments + 1) + moment) * remembers + i, k.Load( "u32", k.Given( 0 ), s * 4 + column ) * remembers + i);
			var isThere = k.Load( "u32", k.Given( 0 ), s * 4 + 1 ) > 0;
			k.If( i < remembers, () => k.If( isThere, () => { if ( back ) k.Store( k.Given( 1 ), theirs, k.Load( "f32", k.Given( 2 ), ours ) ); else k.Store( k.Given( 2 ), ours, k.Load( "f32", k.Given( 1 ), theirs ) ); } ) );
		} ), (Gpu.Up( remembers ) / Tile, stretches, 1), pieces, remembered.Address, policy.Remembered.Address );
	}

	/// <summary>See how good things looked. That works from just what the player does: what they see, or what's on their mind if they've a memory.</summary>
	void Judge( Gpu.List list, int rows )
	{
		value.Forward( list, rows, 1 );
	}

	/// <summary>Go through some stretches with the networks as they are now. It notes what was remembered at the start of each, and how good things looked at every moment.</summary>
	/// <param name="keeps">Whether what they remember at the end is kept for the next time.</param>
	void Look( Gpu.List list, ulong pieces, int players, int moments, bool keeps )
	{
		Fetch( list, pieces, players, moments );
		Remember( list, pieces, 3, players, moments, 0, true );
		if ( remembers > 0 || keeps ) policy.Forward( list, players, moments );
		if ( keeps ) Remember( list, pieces, 2, players, moments, moments, true );
		Judge( list, players * moments );
		list.Run( gpu.Program( "values", 5, Tile, k =>
		{
			var n = k.Group( 0 ) * Tile + k.Index;
			k.If( n < k.Given( 3 ).As( "u32" ), () =>
			{
				var (row, isThere) = Find( k, k.Given( 0 ), n, k.Given( 4 ).As( "u32" ) );
				k.If( isThere, () => k.Store( k.Given( 2 ), row, k.Load( t, k.Given( 1 ), n * Tile ).As( "f32" ) ) );
			} );
		} ), (Gpu.Up( players * moments ) / Tile, 1, 1), pieces, value.Row( value.Out ), values.Address, (ulong)(players * moments), (ulong)players );
	}

	public override void Begin( Experience all )
	{
		(this.all, isJudged) = (all, false);
		gpu.Wait();
		Give( ref seen, all.Seen, (long)all.Rows * inputs );
		Give( ref fresh, all.Fresh, all.Rows );
		Give( ref remembered, all.Remembered, all.Players * remembers, (long)(all.Players + all.Stretches) * remembers );
		if ( values.Bytes < all.Rows * 4L )
		{
			gpu.Free( values );
			values = gpu.Back( all.Rows * 4L );
		}
		gpu.Move( gpu.New(), 0, found.Address, found.Bytes ).Start();

		var (longest, side, stretch) = (all.Steps.AsSpan( 0, all.Players ).ToArray().Max(), most / ppo.Stretch / Tile * Tile, ppo.Stretch);
		for ( var first = 0; first < all.Players; first += side )
			for ( var from = 0; from <= longest; from += stretch )
			{
				// Everybody's next stretch, where they keep what they remember, and where to note what that was at the start. At the end there's one more look,
				// to see how things stood when it was cut off
				var moments = from == longest ? 1 : stretch;
				var table = Enumerable.Range( first, Math.Min( side, all.Players - first ) ).SelectMany( p => new[] { all.Starts[p] + Math.Min( from, all.Steps[p] ), Math.Clamp( all.Steps[p] + 1 - from, 0, moments ), p, from < all.Steps[p] ? all.Players + all.FirstStretch[p] + from / stretch : p } ).Select( x => (uint)x ).ToArray();
				var players = Gpu.Up( table.Length / 4 );
				Array.Resize( ref table, players * 4 );
				Start( table, ( list, pieces ) => Look( list, pieces, players, moments, true ) );
			}
		gpu.Wait();
		values.As<float>()[..all.Rows].CopyTo( all.Values );
	}

	// --- Learning from it ---

	public override void Learn( ReadOnlySpan<Piece> batch, Aim aim ) => Learn( batch, aim, false );

	/// <summary>Protect a subset of the policy during card-side practice. The value
	/// function remains trainable. True marks the weights the optimizer may change.</summary>
	internal void RestrictPolicy( bool[] open, bool skipProtected = true ) => policy.Restrict( open, skipProtected );

	// For experiments compiled with the trainer. The caller must only add
	// gradients on valid rows of this mini-batch. No call is emitted by default.
	partial void AuxiliaryLoss( Gpu.List list, ulong pieces, int stretches, int rows );

	/// <param name="onlyJudge">Only learn how good things are, and go on playing the same.</param>
	public void Learn( ReadOnlySpan<Piece> batch, Aim aim, bool onlyJudge )
	{
		if ( sampling ) throw new InvalidOperationException( "Sampling only" );
		if ( !isJudged )
		{
			// It's only known how good each decision was since the last time anything was sent
			gpu.Wait();
			Give( ref choices, all.Choices, all.Rows * groups.Length );
			Give( ref logChances, all.LogChances, all.Rows );
			Give( ref advantages, all.Advantages, all.Rows );
			Give( ref returns, all.Returns, all.Rows );
			isJudged = true;
		}

		// There can be some with nothing in them at the end, for it to come out even
		var (count, side) = (0, most / along / least * least);
		if ( side == 0 || batch.IsEmpty ) throw new ArgumentException( "A batch needs at least one piece and space for one tile." );
		var table = new uint[checked((batch.Length + least - 1) / least * least * 4)];
		for ( var n = 0; n < batch.Length; n++ )
		{
			var piece = batch[n];
			if ( piece.Steps < 1 || piece.Steps > along || piece.From < 0 || piece.From > all.Rows - piece.Steps ||
				remembers > 0 && (uint)piece.Stretch >= all.Stretches )
				throw new ArgumentException( $"Invalid training piece {piece} for an unroll length of {along}." );
			(table[n * 4], table[n * 4 + 1], table[n * 4 + 2]) = ((uint)batch[n].From, (uint)batch[n].Steps, (uint)(all.Players + batch[n].Stretch));
			count += batch[n].Steps;
		}
		void Improve( Gpu.List list )
		{
			policy.Step( list, 1f / count, onlyJudge ? 0f : aim.Rate );
			value.Step( list, 1f / count, aim.Rate * 2f );
		}
		Start( table, ( list, pieces ) =>
		{
			for ( var left = table.Length / 4; left > 0; left -= side, pieces += (ulong)side * 16 )
			{
				var (some, rows) = (Math.Min( side, left ), Math.Min( side, left ) * along);
				Fetch( list, pieces, some, along );
				policy.Forward( list, some, along );
				Judge( list, rows );
				list.Run( gpu.Program( ("correct", this, importance != null), 15, Tile, Correct ), (rows / Tile, 1, 1), pieces, choices.Address, logChances.Address, advantages.Address, returns.Address, policy.Row( policy.Out ), value.Row( value.Out ),
					policy.Wrong( policy.Out ), value.Wrong( value.Out ), found.Address, Gpu.Number( aim.Average ), Gpu.Number( aim.Deviation ), Gpu.Number( aim.Exploration ), (ulong)some, expected.Address );

				AuxiliaryLoss( list, pieces, some, rows );
				// Both of them go back at the same time, a stage at a time
				var (one, two) = (policy.Backward( list, some, along, ppo.Peek != null ).GetEnumerator(), value.Backward( list, rows, 1 ).GetEnumerator());
				while ( true )
				{
					list.Wait();
					var (goes, too) = (one.MoveNext(), two.MoveNext());
					if ( !goes && !too ) break;
					if ( goes ) one.Current();
					if ( too ) two.Current();
				}
			}
			if ( ppo.Peek is null ) Improve( list );
		} );
		if ( ppo.Peek is null ) return;
		ppo.Peek( new[] { policy, value }.Select( n => n.Slopes.Select( x => x / count ).ToArray() ).ToArray() );
		Start( [], ( list, _ ) => Improve( list ) );
	}

	/// <summary>What <see cref="Processor"/> does in its Correct, on the card.</summary>
	void Correct( Kernel k )
	{
		var (n, zero, one) = (k.Group( 0 ) * Tile + k.Index, k.Const( "f32", 0 ), k.Const( "f32", 1 ));
		var (row, isThere) = Find( k, k.Given( 0 ), n, k.Given( 13 ).As( "u32" ) );
		V Fact( int which ) => k.Load( "f32", k.Given( which ), row );
		var scores = Enumerable.Range( 0, actions ).Select( o => k.Load( t, k.Given( 5 ), n * Gpu.Up( actions ) + o ).As( "f32" ) ).ToArray();
		var valid = new V[groups.Length];
		var (p, logs, chosen, entropies, now, unsure, guessed, second) = (new V[actions], new V[actions], new V[actions], new V[groups.Length], zero, zero, zero, zero);
		for ( var g = 0; g < groups.Length; g++ )
		{
			var mine = Enumerable.Range( groupStart[g], groups[g] ).ToArray();
			var (best, did) = (mine.Select( o => scores[o] ).Aggregate( ( a, b ) => a.Max( b ) ), k.Load( "u8", k.Given( 1 ), row * groups.Length + g ).As( "u32" ));
			foreach ( var o in mine ) p[o] = (scores[o] - best).Exp;
			var total = mine.Select( o => p[o] ).Aggregate( ( a, b ) => a + b );
			var (less, entropy) = (total.Log, zero);
			foreach ( var o in mine )
			{
				(p[o], logs[o], chosen[o]) = (p[o] / total, scores[o] - best - less, did.Is( o - groupStart[g] ));
				entropy -= p[o] * logs[o];
				if ( g == ppo.Guess ) guessed += chosen[o].Or( logs[o], zero ); else if ( g > ppo.Guess ) second += chosen[o].Or( logs[o], zero ); else now += chosen[o].Or( logs[o], zero );
			}
			entropies[g] = entropy;
			valid[g] = isThere & (did < groups[g]);
			if ( g < ppo.Guess ) unsure += valid[g].Or( entropy, zero );
		}

		// How far to push it, and which way: see Processor.Correct
		var advantage = (Fact( 3 ) - k.Number( 10 )) / k.Number( 11 );
		var apart = (now - Fact( 2 )).Max( k.Const( "f32", -10 ) ).Min( k.Const( "f32", 10 ) );
		var ratio = apart.Exp;
		var push = (advantage > 0).Or( ratio > 1 + Clip, ratio < 1 - Clip ).Or( zero, -advantage * ratio );
		for ( var g = 0; g < groups.Length; g++ )
			for ( var o = groupStart[g]; o < groupStart[g] + groups[g]; o++ )
			{
				var gradient = g >= ppo.Guess ? (p[o] - chosen[o].Or( one, zero )) * ppo.Caring
					: p[o] * (k.Number( 12 ) * (logs[o] + entropies[g]) - push) + chosen[o].Or( push, zero );
				gradient = AdjustAvailability( g, p[o], gradient );
				gradient = WithReference( k, row, g, o, p[o], gradient );
				k.Store( k.Given( 7 ), n * Gpu.Up( actions ) + o, valid[g].Or( gradient, zero ).As( t ) );
			}
		var off = isThere.Or( k.Load( t, k.Given( 6 ), n * Tile ).As( "f32" ) - Fact( 4 ), zero );
		k.Store( k.Given( 8 ), n * Tile, off.As( t ) );

		// In the order that Findings take them
		foreach ( var (what, x) in new[] { one, unsure, off * off, Fact( 4 ), Fact( 4 ) * Fact( 4 ), ratio - one - apart, guessed, second }.Index() ) k.Store( k.Given( 9 ), n * Finds + what, k.Load( "f32", k.Given( 9 ), n * Finds + what ) + isThere.Or( x, zero ) );
	}

	/// <summary>How likely they thought the right answer was, for the first <see cref="Ppo.Guess"/> and for the next.</summary>
	public (double First, double Second) Guessed { get; private set; }

	public override Findings Finish() => Statistics( true );
	public Findings Statistics( bool readWeights = false )
	{
		if ( sampling ) throw new InvalidOperationException( "Sampling only" );
		if ( readWeights ) { policy.Get(); value.Get(); }
		var (total, all) = (new double[Finds], gpu.Fetch<float>( found ));
		for ( var i = 0; i < most * Finds; i++ ) total[i % Finds] += all[i];

		// The next time it's asked, it's about what's happened since
		gpu.Move( gpu.New(), 0, found.Address, found.Bytes ).Start();
		Guessed = (Math.Exp( total[6] / Math.Max( 1, total[0] ) ), Math.Exp( total[7] / Math.Max( 1, total[0] ) ));
		return Findings.From( total[0], total[1], total[2], total[3], total[4], total[5] );
	}
}
