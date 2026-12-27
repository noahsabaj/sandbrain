using System;
using System.Collections.Generic;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

/// <summary>
/// A <see cref="Network"/> that's on the graphics card. The programs for everything between its layers are written here, from its <see cref="GpuPlan"/>,
/// and the way back is worked out from the way there.
/// </summary>
sealed class GpuNetwork
{
	/// <summary>How many parts a gradient is added up in. A batch has to have a multiple of this many tiles.</summary>
	const int Parts = 16, Tile = Gpu.Tile;
	public const int Least = Parts * Tile;

	readonly Gpu gpu;
	readonly bool inference;
	readonly string t;
	readonly GpuPlan plan;

	/// <summary>How big each layer is, how big it is on the card, and where its weights start. Its biases come after them.</summary>
	readonly (int From, int To, int Wide, int Tall, int At)[] shapes;
	readonly int total;
	readonly Gpu.Memory all, weights, rounded, mean, square, slopes, lengths, later;

	/// <summary>What's seen, what's on its mind, and what's decided.</summary>
	public Block Seen => plan.Seen;
	public Block[] Mind => plan.Mind;

	/// <summary>Another network, and what of it this one sees.</summary>
	readonly GpuNetwork lender;
	readonly Block[] lent;
	public Block Out => plan.Out;

	/// <summary>
	/// For each row, 1 to go on remembering or 0 to start afresh. And what's remembered before each moment of each stretch, and after the last,
	/// though some of those in the middle can be missing.
	/// </summary>
	public readonly Gpu.Memory Goes, Remembered;

	readonly int remembers;
	GpuPlan.Run[][] together;

	/// <summary>The one it does it for. Its weights, their average gradients and squares, and how many steps it's taken go back there in the end.</summary>
	readonly Network net;
	(string, Array All)[] Theirs => net.Pieces( "" );

	/// <param name="t">What numbers are kept as: f16 or f32. The weights, and whatever's added up or remembered, are always f32.</param>
	/// <param name="most">How many rows can go through it at once.</param>
	/// <param name="lender">If it sees what's on another network's mind, or what that sees if it doesn't remember anything, it can look there.</param>
	public GpuNetwork( Gpu gpu, string t, Network net, int most, GpuNetwork lender = null, bool inference = false )
	{
		this.inference = inference;
		(this.lender, lent) = (lender, lender?.remembers > 0 ? lender.Mind : lender is null ? null : [lender.Seen]);
		(this.gpu, this.t, this.net, plan, remembers) = (gpu, t, net, new( net.Plan, t, most, gpu.Multiplies( t ) ? 16 : Tile, inference ), net.Plan.Remembers);
		shapes = new (int, int, int, int, int)[net.Plan.Layers.Length];
		foreach ( var (n, (from, to)) in net.Plan.Layers.Index() )
		{
			shapes[n] = (from, to, Gpu.Up( from ), Gpu.Up( to ), total);
			total += (Gpu.Up( from ) + 16) * Gpu.Up( to );
		}
		(all, weights) = (gpu.Card( plan.Bytes ), gpu.Card( total * 4L ));
		// Frozen policies never step Adam or backpropagate. Its buffers dwarf the weights.
		if ( !inference ) (mean, square, slopes, lengths) = (gpu.Card( total * 4L ), gpu.Card( total * 4L ), gpu.Card( total * 4L * Parts ), gpu.Card( Groups * Each * 4 ));
		rounded = t == "f32" ? weights : gpu.Card( (long)total * Kernel.Bytes( t ) );
		(Goes, Remembered, later) = (gpu.Card( most * 4L ), gpu.Card( most * 2L * remembers * 4 ), inference ? default : gpu.Card( (long)most * remembers * 4 ));
		Set();
	}

	// --- What goes on between two layers ---

	/// <summary>
	/// An odd turn, the way there or the way back, for a tile of rows. It's given where all the rows are, who goes on remembering, what's remembered,
	/// and how wrong that was. The group does everything on one level, and then waits for each other.
	/// </summary>
	/// <param name="first">The first of the tile, among those that go side by side.</param>
	/// <param name="start">Where this moment's rows start.</param>
	/// <param name="momentary">Whether they're all from the same moment.</param>
	void Write( Kernel k, GpuPlan.Run[] runs, int down, V first, V start, V moment, int moments, bool momentary, bool back )
	{
		var (rows, goes, kept, late, zero) = (k.Given( 0 ), k.Given( 1 ), k.Given( 2 ), k.Given( 3 ), k.Const( "f32", 0 ));
		// Numbers that are next to each other are done four at a time, if they can be
		var four = false;
		V who = default, row = default;
		void Everybody( int size, Action<V> what, int step = 1 ) => k.Each( down * size, Together * step, n =>
		{
			n += k.Index * step;
			void One()
			{
				who = first + n / size;
				row = who + start;
				what( n % size );
			}
			if ( down * size % (Together * step) == 0 ) One(); else k.If( n < down * size, One );
		} );

		// Somewhere in a row
		V Place( Dictionary<int, long> rooms, Block x, V i ) => row * Gpu.Up( plan.Things[x.Of].Size ) + i + (rooms[x.Of] / Kernel.Bytes( plan.Type( rooms, x.Of ) ) + x.At);
		V Read( Dictionary<int, long> rooms, Block x, V i ) => rooms == plan.Values && plan.Things[x.Of] is { Repeats: true } y ? Read( plan.Values, y.From[0], (i + x.At) / y.Wide )
			: rooms == plan.Values && momentary && plan.Things[x.Of].Recalls >= 0 ? Recalled( plan.Things[x.Of], i + x.At )
			: k.Load( four ? Kernel.Four( plan.Type( rooms, x.Of ) ) : plan.Type( rooms, x.Of ), rows, Place( rooms, x, i ) ).As( "f32" );

		// What's remembered is looked up where it's kept, in 32 bits, because it can change by very little at a time
		V Recalled( GpuPlan.Thing x, V i )
		{
			var goesOn = k.Load( "f32", goes, row );
			return k.Load( four ? Kernel.Four( "f32" ) : "f32", kept, (who * (moments + 1) + moment) * remembers + i + plan.Memories[x.Recalls] ) * (four ? k.Spread( goesOn ) : goesOn);
		}
		void Put( Dictionary<int, long> rooms, Block x, V i, V what ) => k.Store( rows, Place( rooms, x, i ), what.As( plan.Type( rooms, x.Of ) ) );
		void Blame( Block x, V i, V by, bool first ) => Put( plan.Wrongs, x, i, first ? by : Read( plan.Wrongs, x, i ) + by );

		// Two tables multiplied. If one's left out it's all ones
		V Sum( int count, bool largest, Func<V, V> of )
		{
			var sum = k.Let( largest ? k.Const( "f32", -1e30 ) : zero );
			k.Each( count, 1, d => sum.Now = largest ? sum.Now.Max( of( d ) ) : sum.Now + of( d ) );
			return sum.Now;
		}
		V? Left( GpuPlan.Thing x, V r, V d ) => x.From[0].Length > 0 ? Read( plan.Values, x.From[0], r * x.Deep + d ) : null;
		V? Right( GpuPlan.Thing x, V d, V c ) => x.From[1].Length > 0 ? Read( plan.Values, x.From[1], d * x.Wide + c ) : null;
		static V Both( V? a, V? b ) => a is { } x ? b is { } y ? x * y : x : b.Value;
		void Table( GpuPlan.Run r, GpuPlan.Thing x )
		{
			if ( !back )
			{
				Everybody( x.Size, i => Put( plan.Values, x.Home, i, Sum( x.Deep, x.Largest, d => Both( Left( x, i / x.Wide, d ), Right( x, d, i % x.Wide ) ) ) ) );
				return;
			}
			for ( var side = 0; side < 2; side++ )
			{
				var (from, isLeft) = (x.From[side], side == 0);
				if ( !plan.Blames.Contains( (r, from) ) ) continue;
				V Wrong( V r, V c ) => Read( plan.Wrongs, x.Home, r * x.Wide + c );
				Everybody( from.Length, i => Blame( from, i, isLeft
					? Sum( x.Wide, false, c => Both( Wrong( i / x.Deep, c ), Right( x, i % x.Deep, c ) ) )
					: Sum( x.Rows, false, r => Both( Wrong( r, i % x.Wide ), Left( x, r, i / x.Wide ) ) ), plan.Firsts.Contains( (r, from) ) ) );
			}
		}

		// Everything in a run, for one of its numbers. It's all fetched before any of it's used
		void Do( GpuPlan.Run r, V i )
		{
			V Kept( V moment, int memory ) => (who * (moments + 1) + moment) * remembers + i + plan.Memories[memory];
			V Late( int memory ) => who * remembers + i + plan.Memories[memory];
			var (recalls, keeps) = (r.All.Where( x => x.Recalls >= 0 ).ToArray(), r.All.Where( x => x.Keeps >= 0 ).ToArray());
			V Get( V from, V i ) => k.Load( four ? Kernel.Four( "f32" ) : "f32", from, i );
			var goesOn = recalls.Length == 0 ? default : k.Load( "f32", goes, row );
			if ( four && recalls.Length > 0 ) goesOn = k.Spread( goesOn );
			var tells = r.All.Where( x => back && plan.Tells( x ) ).ToArray();
			var got = r.From.ToDictionary( f => f, f => back && r.All.All( x => !x.From.Contains( f ) || tells.Contains( x ) ) ? k.Unseen( four ? Kernel.Four( "f32" ) : "f32" ) : Read( plan.Values, f, i ) );
			var (was, since, made) = (recalls.ToDictionary( x => x, x => Get( kept, Kept( moment, x.Recalls ) ) ), k.Here, new Dictionary<int, V>());
			foreach ( var x in r.All )
				if ( tells.Contains( x ) )
				{
					made[x.Id] = Read( plan.Values, x.Home, i );
					k.Remember( made[x.Id], made.TryGetValue( x.From[0].Of, out var v ) ? v : got[x.From[0]], x.Slope );
				}
				else made[x.Id] = x.Recalls >= 0 ? was[x] * goesOn : x.Each( x.From.Select( f => made.TryGetValue( f.Of, out var v ) ? v : got[f] ).ToArray() );
			if ( !back )
			{
				foreach ( var x in r.All.Where( x => plan.Values.ContainsKey( x.Home.Of ) ) ) Put( plan.Values, x.Home, i, made[x.Id] );
				foreach ( var x in keeps ) k.Store( kept, Kept( moment + 1, x.Keeps ), made[x.Id] );
				return;
			}
			var ends = r.All.Where( x => plan.Wrongs.ContainsKey( x.Home.Of ) ).Select( x => (made[x.Id], Read( plan.Wrongs, x.Home, i )) ).Concat( keeps.Select( x => (made[x.Id], Get( late, Late( x.Keeps ) )) ) ).ToArray();
			var (slope, none) = (k.Back( since, ends ), four ? k.Const( Kernel.Four( "f32" ), 0 ) : zero);
			foreach ( var f in r.From.Where( f => plan.Blames.Contains( (r, f) ) ) ) Blame( f, i, slope( got[f] ) ?? none, plan.Firsts.Contains( (r, f) ) );
			foreach ( var x in recalls ) k.Store( late, Late( x.Recalls ), slope( was[x] ) ?? none );
		}
		var levels = runs.Where( r => back || !r.All[0].Repeats ).GroupBy( r => r.Level );
		foreach ( var level in back ? levels.Reverse() : levels )
		{
			foreach ( var r in level )
				if ( r.All[0].Each is null ) Table( r, r.All[0] );
				else
				{
					four = r.Size % 4 == 0 && r.From.All( f => f.At % 4 == 0 && !plan.Things[f.Of].Repeats ) && r.All.All( x => x.Home.At % 4 == 0 )
						&& remembers % 4 == 0 && r.All.Select( x => Math.Max( x.Recalls, x.Keeps ) ).Concat( r.From.Select( f => plan.Things[f.Of].Recalls ) ).All( m => m < 0 || plan.Memories[m] % 4 == 0 );
					Everybody( r.Size, i => Do( r, i ), four ? 4 : 1 );
					four = false;
				}
			k.Meet();
		}
	}

	/// <summary>
	/// How many rows a group takes, and in what steps it can go along them. A lot of small groups do best, because then somebody always has something to do while
	/// others wait for memory. In a PC, tiles like these take groups of no more than 64.
	/// </summary>
	int Down => gpu.Multiplies( t ) ? 16 : Tile;
	int Along => Down;
	const int Teams = 2;

	/// <summary>How many threads there are in a group that goes through several turns.</summary>
	int Together => gpu is Metal ? Teams * 32 : Sums.Together( gpu, t );

	// --- Going through it ---

	/// <summary>Where a row is, and where how wrong it was is.</summary>
	public ulong Row( Block x ) => all.Address + (ulong)plan.Values[x.Of];
	public ulong Wrong( Block x ) => all.Address + (ulong)plan.Wrongs[x.Of];
	ulong Biases( Gpu.Memory of, int l ) => of.Address + (ulong)(shapes[l].At + (long)shapes[l].Tall * shapes[l].Wide) * 4;
	ulong Weights( int l ) => rounded.Address + (ulong)((long)shapes[l].At * Kernel.Bytes( t ));

	/// <summary>
	/// Do some turns one after the other. Each group takes a tile of rows through all of them, so nobody has to wait for the rest of the card. If it's
	/// a moment at a time, they go through all of their moments too.
	/// </summary>
	void Through( Gpu.List list, GpuPlan.Run[][] turns, int stretches, int moments, bool follows, bool back )
	{
		if ( turns.Length == 0 ) return;

		var down = Down;
		list.Run( gpu.Program( (this, "through", turns, follows ? moments : 0, back), 8, Together, k =>
		{
			var side = k.Given( 6 ).As( "u32" );
			void All( V first, V start, V moment )
			{
				for ( var n = 0; n < turns.Length; n++ )
				{
					var turn = turns[back ? turns.Length - 1 - n : n];
					if ( !turn[0].All[0].IsLayer ) Write( k, turn, down, first, start, moment, moments, follows || moments == 1, back );
					else if ( n + 1 < turns.Length && (back ? Leads( turn, turns[turns.Length - 2 - n] ) : Follows( turn, turns[n + 1] )) ) Layer( k, turn[0], down, first + start, back, turns[back ? turns.Length - 1 - ++n : ++n][0] );
					else foreach ( var r in turn ) Layer( k, r, down, first + start, back );
				}
			}
			var mine = k.Group( 0 ) * down;
			if ( follows ) k.Each( moments, 1, n =>
			{
				var moment = back ? k.Const( "u32", moments - 1 ) - n : n;
				All( mine, moment * side, moment );
			} );
			else All( mine, k.Const( "u32", 0 ), k.Const( "u32", 0 ) );
		} ), (Gpu.Up( follows ? stretches : stretches * moments ) / down, 1, 1), all.Address, Goes.Address, Remembered.Address, later.Address, rounded.Address, weights.Address, (ulong)stretches, (lender ?? this).all.Address );
	}

	/// <summary>How much of something has to be gone through. Something that's only for multiplying can stop soon after the last number.</summary>
	int Fit( int size ) => gpu.Multiplies( t ) ? (size + Along - 1) / Along * Along : Gpu.Up( size );

	/// <summary>A layer, for a tile of rows from this one.</summary>
	/// <param name="then">What's done with every number that comes out of it, if that's all there is to the next turn.</param>
	void Layer( Kernel k, GpuPlan.Run run, int down, V row, bool back, GpuPlan.Run then = null )
	{
		var x = run.All[0];
		var ((inside, outside, wide, tall, at), none) = (shapes[x.Layer], k.Const( "u32", 0 ));
		V Place( Dictionary<int, long> rooms, Block of ) => k.Given( 0 ) + rooms[of.Of] + (row.As( "u64" ) * ((long)Gpu.Up( plan.Things[of.Of].Size ) * Kernel.Bytes( plan.Type( rooms, of.Of ) ))) + (double)of.At * Kernel.Bytes( plan.Type( rooms, of.Of ) );
		V Weights( int which, long i, string t ) => k.Given( which ) + (double)i * Kernel.Bytes( t );
		V At( Block of, V r, V c ) => r * Gpu.Up( plan.Things[of.Of].Size ) + c;
		void Tiles( int size, Action<V, int> some )
		{
			var whole = size / Tile * Tile;
			if ( whole > 0 ) k.Each( whole, Tile, column => some( column, Tile ) );
			if ( size > whole ) some( k.Const( "u32", whole ), size - whole );
		}
		if ( back )
		{
			foreach ( var (from, past) in Places( x ) )
			{
				if ( !plan.Blames.Contains( (run, from) ) ) continue;

				// How wrong whatever went in was, and if something else can be done with that, straight away
				var y = then?.All[0];
				var to = then is null ? from : y.From[0];
				Tiles( Fit( from.Length ), ( column, across ) => Sums.Multiply( gpu, k, t, Fit( outside ), tall, false, wide, false, Gpu.Up( plan.Things[to.Of].Size ), plan.Things[to.Of].Wrong, adds: !plan.Firsts.Contains( (run, from) ),
					down: down, across: across, teams: Teams, within: (Place( plan.Wrongs, x.Home ), Weights( 4, at + past, t ), Place( plan.Wrongs, to ), none, none, column),
					also: then is null ? null : ( r, c, v ) => v * y.Slope( k.Load( plan.Things[from.Of].T, Place( plan.Values, from ), At( from, r, column + c ) ).As( "f32" ) ),
					tile: then is null ? null : ( s, v ) => v * y.Slope( s.LoadPiece( $"m:{plan.Things[from.Of].T}:2:{down}:{across}:2", Place( plan.Values, from ), column, Gpu.Up( plan.Things[from.Of].Size ) ).As( "f32" ) ) ) );
			}
			k.Meet();
			return;
		}
		var sources = Sources( x ).Select( s => (A: k.Given( s.Lent ? 7 : 0 ) + s.Plan.Values[s.Of.Of] + row.As( "u64" ) * ((long)Gpu.Up( s.Plan.Things[s.Of.Of].Size ) * Kernel.Bytes( t )) + (double)s.Of.At * Kernel.Bytes( t ), Wide: Gpu.Up( s.Plan.Things[s.Of.Of].Size ), Deep: Fit( s.Of.Length )) ).ToArray();
		Tiles( Fit( outside ), ( column, across ) => Sums.Multiply( gpu, k, t, sources[0].Deep, sources[0].Wide, false, wide, true, tall, t, biases: true,
				down: down, across: across, teams: Teams, within: (sources[0].A, Weights( 4, at, t ), Place( plan.Values, x.Home ), Weights( 5, at + (long)tall * wide, "f32" ), none, column), more: sources[1..],
				also: then is null ? null : ( r, c, v ) =>
				{
					var made = new Dictionary<int, V>();
					foreach ( var y in then.All )
					{
						made[y.Id] = y.Each( y.From.Select( f => made.TryGetValue( f.Of, out var had ) ? had : v ).ToArray() );
						if ( !plan.Values.ContainsKey( y.Home.Of ) ) continue;

						// What comes after it in the same row could be somebody else's
						void Keep() => k.Store( Place( plan.Values, y.Home ), At( y.Home, r, column + c ), made[y.Id].As( plan.Things[y.Home.Of].T ) );
						if ( outside % 16 == 0 ) Keep(); else k.If( column + c < outside, Keep );
					}

					return IsAsked( x, then ) ? v : null;
				}, tile: then is null ? null : ( s, v ) =>
				{
					foreach ( var y in then.All.Where( y => plan.Values.ContainsKey( y.Home.Of ) ) )
					{
						// Everything on the way there is worked out again for each of them, but there's hardly ever more than one
						V Made( GpuPlan.Thing z, V it ) => z.Each( z.From.Select( f => then.All.FirstOrDefault( a => a.Id == f.Of ) is { } a ? Made( a, it ) : it ).ToArray() );
						s.StorePiece( Place( plan.Values, y.Home ), column, s.Map( v, it => Made( y, it ) ).As( plan.Things[y.Home.Of].T ), Gpu.Up( plan.Things[y.Home.Of].Size ) );
					}
					return IsAsked( x, then ) ? v : null;
				} ) );
		k.Meet();
	}

	/// <summary>Whether anybody will ask what came out of a layer, apart from what's done with it straight away. Often nobody ever will.</summary>
	bool IsAsked( GpuPlan.Thing layer, GpuPlan.Run then ) => layer.Home.Of == plan.Out.Of || plan.Mind.Any( f => f.Of == layer.Home.Of )
		|| plan.Things.Any( y => y.From.Any( f => f.Of == layer.Home.Of ) && !(then.All.Contains( y ) && plan.Tells( y )) );

	/// <summary>Everything that goes into a layer, and how far along each of them starts.</summary>
	static IEnumerable<(Block From, int Past)> Places( GpuPlan.Thing x )
	{
		var past = 0;
		foreach ( var f in x.From )
		{
			yield return (f, past);
			past += f.Length;
		}
	}

	/// <summary>Where to find it. If this network sees what's on another one's mind, it looks there.</summary>
	IEnumerable<(GpuPlan Plan, Block Of, int Past, bool Lent)> Sources( GpuPlan.Thing x )
	{
		foreach ( var (from, past) in Places( x ) )
		{
			var further = past;
			if ( lender is null || from.Of != plan.Seen.Of ) yield return (plan, from, past, false);
			else foreach ( var f in lent )
			{
				yield return (lender.plan, f, further, true);
				further += f.Length;
			}
		}
	}

	/// <summary>The same for the way back: whether all that went into a layer was one thing that says by itself how much it changes, and that nobody else had any use for.</summary>
	bool Leads( GpuPlan.Run[] layers, GpuPlan.Run[] before )
	{
		if ( !gpu.Multiplies( t ) || layers.Length != 1 || before.Length != 1 || before[0].All.Length != 1 || layers[0].All[0].From.Length != 1 ) return false;
		var (from, y) = (layers[0].All[0].From[0], before[0].All[0]);
		return y.Home == from && y.Size == plan.Things[from.Of].Size && (y.Size % 16 == 0 || gpu is not Metal) && plan.Tells( y ) && plan.Blames.Count( b => b.Of.Of == from.Of ) == 1 && plan.Firsts.Contains( (layers[0], from) )
			&& plan.Firsts.Contains( (before[0], y.From[0]) ) && y.From[0] == plan.Things[y.From[0].Of].Home && plan.Things[y.From[0].Of].Wrong == t;
	}

	static IEnumerable<(int From, int Size)> Cut( int size, int tile )
	{
		if ( size >= tile ) yield return (0, tile);
		if ( size % tile > 0 ) yield return (size / tile * tile, size % tile);
	}

	/// <summary>Whether a turn does nothing but change every number that came out of the layer before it, each by itself. Then it can be done while they're still at hand.</summary>
	bool Follows( GpuPlan.Run[] layers, GpuPlan.Run[] next ) => gpu.Multiplies( t ) && layers.Length == 1 && next.Length == 1 && next[0].From.Length == 1
		&& next[0].From[0] == layers[0].All[0].Home && next[0].All.All( x => x.Each is not null && x.Recalls < 0 && x.Keeps < 0 && (gpu is Metal || x.Size % Tile == 0 || x.Home == plan.Things[x.Home.Of].Home && x.Size == plan.Things[x.Home.Of].Size) && x.From.All( f => f == next[0].From[0] || next[0].All.Any( y => y.Id == f.Of ) ) );

	/// <summary>
	/// Go through so many stretches of so many moments. What's seen has to be there already, and so does what's remembered at the start. If there's more than one moment,
	/// it takes a whole number of tiles of stretches, so that each moment starts with a new one.
	/// </summary>
	public void Forward( Gpu.List list, int stretches, int moments )
	{
		// If there's only one moment there's nobody to wait for, so it all goes at once
		if ( moments == 1 )
			One( list.Wait(), stretches );
		else for ( int i = 0; i < plan.Parts.Length; i++ )
			Through( list.Wait(), plan.Parts[i], stretches, moments, i == 1, false );
		list.Wait();
	}

	/// <summary>Forward a single moment. The caller owns both surrounding barriers.
	/// Independent networks can place their dispatches between the same two barriers.</summary>
	internal void One( Gpu.List list, int stretches ) =>
		Through( list, together ??= plan.Parts.SelectMany( p => p ).ToArray(), stretches, 1, false, false );

	/// <summary>
	/// And back again, from how wrong what it decided was, adding up how all the weights should have been different. It comes in stages, that have to wait
	/// for each other. Whatever's in one stage can happen at the same time, and so can a stage of another network.
	/// </summary>
	public IEnumerable<Action> Backward( Gpu.List list, int stretches, int moments, bool inspectAll = false )
	{
		if ( inference ) throw new InvalidOperationException( "Inference only" );
		var all = stretches * moments;
		if ( all % Least != 0 ) throw new ArgumentException( $"It takes a multiple of {Least} decisions" );
		var needed = inspectAll ? null : layerActive;
		if ( needed != null )
		{
			if ( !needed.Contains( true ) ) yield break;
			// An independent affine readout already has its output errors. No input
			// errors or recurrent adjoints are needed when this is the only update.
			if ( readoutOnly != null )
			{
				yield return () => Slope( list, readoutOnly, all );
				yield break;
			}
		}
		if ( plan.Untidy.Count > 0 || remembers > 0 ) yield return () =>
		{
			foreach ( var id in plan.Untidy ) gpu.Move( list, 0, Wrong( plan.Things[id].Home ), (long)all * Gpu.Up( plan.Things[id].Size ) * Kernel.Bytes( plan.Things[id].Wrong ) );
			if ( remembers > 0 ) gpu.Move( list, 0, later.Address, (long)stretches * remembers * 4 );
		};

		// Once it's known how wrong everything was that came out of a layer, its slopes can be added up while the rest goes on. If two of them share their
		// weights, one waits for the other
		var ready = new Queue<GpuPlan.Thing>();
		var busy = new HashSet<int>();
		void Slopes()
		{
			busy.Clear();
			for ( var n = ready.Count; n > 0; n-- )
			{
				var x = ready.Dequeue();
				if ( busy.Add( x.Layer ) ) Slope( list, x, all ); else ready.Enqueue( x );
			}
		}
		foreach ( var (part, follows) in new[] { (2, false), (1, true), (0, false) } )
		{
			var turns = plan.Parts[part];
			if ( turns.Length == 0 ) continue;
			yield return () => { Slopes(); Through( list, turns, stretches, moments, follows, true ); };
			// Still propagate through protected layers to train earlier weights.
			// Only their own parameter derivative can be omitted here.
			foreach ( var x in turns.SelectMany( t => t ).Select( r => r.All[0] ).Where( x => x.IsLayer && plan.Matters( x ) ) )
				if ( needed == null || needed[x.Layer] ) ready.Enqueue( x );
		}
		while ( ready.Count > 0 ) yield return Slopes;
	}

	/// <summary>How all the weights of a layer should have been different.</summary>
	void Slope( Gpu.List list, GpuPlan.Thing x, int all )
	{
		var (_, outside, wide, tall, at) = shapes[x.Layer];

		// Whole tiles, and then what's left over on both sides. A Mac likes them narrow, and what's right for the biases better by itself
		var (isMac, narrow) = (gpu is Metal, gpu is Metal ? Tile / 2 : Tile);
		foreach ( var from in Sources( x ) )
		{
			var (size, there) = (Fit( from.Of.Length ), Gpu.Up( from.Plan.Things[from.Of.Of].Size ));
			foreach ( var (row, down) in Cut( Fit( outside ), Tile ) )
				foreach ( var (column, across) in Cut( size, narrow ) )
				{
					var totals = !isMac && column == 0 && from.Past == 0;
					list.Run( gpu.Program( ("slopes", t, all / Parts, total, tall, wide, there, row, down, column, across, totals), 4, isMac ? 32 : Sums.Together( gpu, t ), k =>
							Sums.Multiply( gpu, k, t, all / Parts, tall, true, there, false, wide, "f32", adds: true, totals: totals, apart: total, down: down, across: across, after: (row, column), teams: 1 ) ),
						(across == narrow ? size / narrow : 1, down == Tile ? Fit( outside ) / Tile : 1, Parts), Wrong( x.Home ),
						(from.Lent ? lender : this).all.Address + (ulong)from.Plan.Values[from.Of.Of] + (ulong)from.Of.At * (ulong)Kernel.Bytes( t ), slopes.Address + (ulong)(at + from.Past) * 4, Biases( slopes, x.Layer ) );
				}
		}
		if ( isMac ) list.Run( gpu.Program( ("totals", t, all / Parts, total, tall), 2, 128, k => Sums.Total( k, t, all / Parts, tall, total ) ), ((Fit( outside ) + Tile - 1) / Tile, 1, Parts), Wrong( x.Home ), Biases( slopes, x.Layer ) );
	}

	// --- Learning ---

	const int Groups = 64, Each = 256;

	Gpu.Memory trainable;
	bool[] layerActive;
	GpuPlan.Thing readoutOnly;

	/// <summary>Use checkpoint order. Protected parameters and both their moments stay
	/// unchanged, and their gradients do not contribute to global norm clipping.
	/// Bind once for the lifetime of this optimizer. Reapply after loading a checkpoint.</summary>
	internal void Restrict( bool[] open, bool skipProtected = true )
	{
		if ( inference || trainable.Bytes != 0 ) throw new InvalidOperationException( "Restrict a trainable network only once." );
		if ( open == null || open.Length != net.Parameters.Length ) throw new ArgumentException( "Supply one flag per parameter." );
		var flags = new float[total];
		Arrange( Array.ConvertAll( open, x => x ? 1f : 0f ), flags, false );
		trainable = gpu.Card( total );
		gpu.Send<byte>( Array.ConvertAll( flags, x => (byte)x ), trainable );
		if ( !skipProtected ) return;
		layerActive = new bool[shapes.Length];
		int start = 0;
		for ( int i = 0; i < shapes.Length; i++ )
		{
			int length = (shapes[i].From + 1) * shapes[i].To;
			layerActive[i] = open.AsSpan( start, length ).Contains( true );
			start += length;
		}
		var last = plan.Things[plan.Out.Of];
		if ( last.IsLayer && last.Home == plan.Out && last.Slope == null &&
			layerActive[last.Layer] && layerActive.Count( v => v ) == 1 &&
			plan.Things.Count( t => t.Layer == last.Layer ) == 1 )
			readoutOnly = last;
	}

	/// <summary>One step of Adam, with the gradient limited to a length, just as <see cref="Network.StepSlice"/> does it. If the numbers got too big for 16 bits, nothing changes.</summary>
	/// <param name="share">What to multiply the gradient by first.</param>
	public void Step( Gpu.List list, float share, float rate )
	{
		var steps = ++((int[])Theirs[3].All)[0];

		// Everybody adds up some of it, and then the first in each group adds that up
		bool masked = trainable.Bytes > 0;
		list.Run( gpu.Program( (this, "measure", masked), 4, Each, k =>
		{
			var (g, sums, me, zero) = (k.Given( 0 ), k.Given( 1 ), k.Group( 0 ) * Each + k.Index, k.Const( "f32", 0 )); var sum = k.Let( zero );
			k.Each( total, Groups * Each, n => k.If( n + me < total, () =>
			{
				var slope = Enumerable.Range( 0, Parts ).Select( p => k.Load( "f32", g, n + me + (double)p * total ) ).Aggregate( ( a, b ) => a + b ) * k.Number( 2 );

				// Tensor cores leave the biases' slopes in all 16 of the rows that there's room for. Only the first of them count
				foreach ( var s in shapes ) slope = (n + me < s.At + (s.Wide + 1) * s.Tall).Or( slope, (n + me < s.At + (s.Wide + 16) * s.Tall).Or( zero, slope ) );
				if ( masked ) slope = k.Load( "u8", k.Given( 3 ), n + me ).As( "u32" ).Is( 0 ).Or( zero, slope );
				k.Store( g, n + me, slope );
				sum.Now += slope * slope;
			} ) );
			k.Store( sums, me, sum.Now );
			k.Meet();
			k.If( k.Index.Is( 0 ), () =>
			{
				k.Each( Each - 1, 1, n => sum.Now += k.Load( "f32", sums, me + n + 1 ) );
				k.Store( sums, me, sum.Now );
			} );
		} ), (Groups, 1, 1), slopes.Address, lengths.Address, Gpu.Number( share ), trainable.Address ).Wait();
		list.Run( gpu.Program( (this, "adam", masked), 9, Each, k =>
		{
			var (i, zero) = (k.Group( 0 ) * Each + k.Index, k.Const( "f32", 0 ));
			var squared = k.Let( zero );
			k.Each( Groups, 1, n => squared.Now += k.Load( "f32", k.Given( 5 ), n * Each ) );
			V Get( int n ) => k.Load( "f32", k.Given( n ), i );
			var update = squared.Now < 1e30;
			if ( masked ) update &= k.Load( "u8", k.Given( 8 ), i ).As( "u32" ) > 0;
			k.If( update, () =>
			{
				var g = Get( 3 ) * (0.5 / (squared.Now.Root + 1e-8)).Min( k.Const( "f32", 1 ) );
				var (m, s) = (Get( 1 ) * 0.9 + g * 0.1, Get( 2 ) * 0.999 + g * g * 0.001);
				var now = Get( 0 ) - m * k.Number( 6 ) / ((s * k.Number( 7 )).Root + 1e-5);
				foreach ( var (n, x) in new[] { (0, now), (1, m), (2, s) } ) k.Store( k.Given( n ), i, x );
				k.Store( k.Given( 4 ), i, now.As( t ) );
			} );
			for ( var p = 0; p < Parts; p++ ) k.Store( k.Given( 3 ), i + (double)p * total, zero );
		} ), (total / Each, 1, 1), weights.Address, mean.Address, square.Address, slopes.Address, rounded.Address, lengths.Address, Gpu.Number( rate / (1f - MathF.Pow( 0.9f, steps )) ), Gpu.Number( 1f / (1f - MathF.Pow( 0.999f, steps )) ), trainable.Address ).Wait();
	}

	/// <summary>Take everything from the network it was made from, or give it back.</summary>
	public void Set()
	{
		foreach ( var (from, to) in Pieces )
		{
			if ( gpu is Metal && to.At != 0 && rounded == weights )
			{
				gpu.Wait();
				Arrange( from, to.As<float>(), false );
				continue;
			}
			var ours = new float[to.Bytes / 4];
			Arrange( from, ours, false );
			gpu.Send<float>( ours, to );
			if ( to == weights && rounded != weights ) gpu.Send<Half>( Array.ConvertAll( ours, x => (Half)x ), rounded );
		}
	}
	public void Get()
	{
		foreach ( var (to, from) in Pieces ) Arrange( to, gpu.Fetch<float>( from ), true );
		net.Changed();
	}
	IEnumerable<(float[], Gpu.Memory)> Pieces => (inference ? new[] { weights } : new[] { weights, mean, square }).Select( ( m, n ) => ((float[])Theirs[n].All, m) );

	/// <summary>Layers are cut into tiles on the card, so they have gaps between them.</summary>
	void Arrange( float[] theirs, Span<float> ours, bool back )
	{
		var at = 0;
		foreach ( var s in shapes )
			for ( var o = 0; o <= s.To; o++ )
			{
				var a = theirs.AsSpan( at, o < s.To ? s.From : s.To );
				var b = ours.Slice( s.At + (o < s.To ? o : s.Tall) * s.Wide, a.Length );
				if ( back ) b.CopyTo( a ); else a.CopyTo( b );
				at += a.Length;
			}
	}

	/// <summary>For checking: the gradient, before it's used.</summary>
	public float[] Slopes
	{
		get
		{
			var (got, sum, one) = (gpu.Fetch<float>( slopes ), new float[net.Parameters.Length], new float[net.Parameters.Length]);
			for ( var p = 0; p < Parts; p++ )
			{
				Arrange( one, got.AsSpan( p * total, total ), true );
				for ( var i = 0; i < sum.Length; i++ ) sum[i] += one[i];
			}
			return sum;
		}
	}
}
