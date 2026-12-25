using System;
using System.Collections.Generic;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

/// <summary>
/// A <see cref="Plan"/>, as it's done on the graphics card. Layers go on even turns, each as one big multiplication for every moment at once.
/// Everything between two layers goes on the odd turn, all together. If anything is remembered, the turns that have a say in it are gone through a moment at a time.
/// Everything it comes to has a row for each stretch at the first moment, and then for each of them at the next.
/// </summary>
sealed class GpuPlan
{
	/// <summary>
	/// Something that's worked out: each number from the ones in the same place in From, or two tables multiplied, so many Rows of the first
	/// by the second. Either of them can be left out, for all ones. If it's neither, it's a row for others to write in, or for a layer to.
	/// </summary>
	public sealed record Thing( int Id, int Turn, int Size, string Sort, Block[] From, Func<V[], V> Each, int Rows, int Layer )
	{
		/// <summary>What it's kept as, and what it's kept as how wrong it was.</summary>
		public string T = Sort;
		public string Wrong => Sort;

		/// <summary>Where it goes, which can be in some other row.</summary>
		public Block Home = new( Id, 0, Size );

		/// <summary>How much it changes with what it was made from, if it's enough to know what it came to.</summary>
		public Func<V, V> Slope;

		/// <summary>Which memory it recalls, or is to be remembered in.</summary>
		public int Recalls = -1, Keeps = -1;

		/// <summary>Whether it's the largest of them instead of what they add up to. That makes no difference to what comes of it, so nothing goes back through it.</summary>
		public bool Largest;
		public int Wide => Size / Rows;
		public int Deep => From[1].Length > 0 ? From[1].Length / Wide : From[0].Length / Rows;
		public bool IsLayer => Layer >= 0;
		public bool IsRow => Each is null && Rows == 0;

		/// <summary>Whether it's only each of From several times over. Nobody writes that down, because they can look in From. But going back there's a lot to add up.</summary>
		public bool Repeats => Rows > 0 && From[1].Length == 0 && Deep == 1;

		/// <summary>What it can say how wrong it was.</summary>
		public Block[] Blames => Largest ? [] : From;
	}

	/// <summary>Things of the same size that can be done together, because whatever they need from each other is in the same place. Or a table, or a layer.</summary>
	public sealed record Run( int Turn, int Level, Thing[] All )
	{
		public int Size => All[0].Size;

		/// <summary>What they need that isn't among them.</summary>
		public Block[] From { get; } = All.SelectMany( x => x.From ).Where( f => f.Length > 0 && !All.Any( y => y.Id == f.Of ) ).Distinct().ToArray();
	}

	public readonly List<Thing> Things = new();

	/// <summary>What there is to do on each turn, in order: before anything's remembered, what goes a moment at a time, and what comes after that.</summary>
	public readonly Run[][][] Parts;

	/// <summary>Where each row that's written down starts, in bytes, and where how wrong it was does, and how much room that takes altogether.</summary>
	public readonly Dictionary<int, long> Values = new(), Wrongs = new();
	public readonly long Bytes;

	/// <summary>Everything that says how wrong something was, and which of those are the first to. In some rows nobody can be first, so they have to start from zeros.</summary>
	public readonly HashSet<(Run By, Block Of)> Blames = new(), Firsts = new();
	public readonly HashSet<int> Untidy = new();

	/// <summary>What's seen, what's on its mind, and what's decided.</summary>
	public readonly Block Seen, Out;
	public readonly Block[] Mind;

	/// <summary>Where each memory starts among everything that's remembered. It's in the same order as in the library.</summary>
	public readonly List<int> Memories = new();

	/// <summary>Where the turns of each part start.</summary>
	const int Part = 1 << 20;

	/// <param name="t">What rows are kept as: f16 or f32. Whatever goes round with a memory is always f32, since that can change by very little at a time.</param>
	/// <param name="most">How many rows can go through it at once.</param>
	/// <param name="along">In what steps a table can be gone along.</param>
	public GpuPlan( Plan plan, string t, int most, int along )
	{
		var (made, last) = (plan.made, plan.made.FindLastIndex( e => e.Op < Op.Recall ));
		var own = Enumerable.Range( 0, made.Count ).Where( i => made[i].Op == Op.Layer && made[i].Number == i ).ToList();

		// Whatever depends on what's remembered has to wait for it. If it also has a say in what's remembered next, it has to go a moment at a time
		var (waits, leads, turns) = (new bool[made.Count], new bool[made.Count], new int[made.Count]);
		for ( var i = 0; i < made.Count; i++ ) waits[i] = made[i].Op is Op.Recall or Op.Remember || made[i].From.Any( x => waits[x.Of] );
		for ( var i = made.Count - 1; i >= 0; i-- ) if ( leads[i] |= made[i].Op == Op.Remember ) foreach ( var x in made[i].From ) leads[x.Of] = true;
		for ( var i = 0; i < made.Count; i++ )
		{
			var before = made[i].From.Select( x => turns[x.Of] ).Append( !waits[i] ? 0 : leads[i] ? Part : Part * 2 ).Max();
			turns[i] = made[i].Op == Op.Layer ? before / 2 * 2 + 2 : made[i].Op == Op.See ? 0 : before | 1;
		}

		// What each step takes, and where it ends up
		var (where, remembers) = (new Block[made.Count], 0);

		// Several things side by side, that only layers take, and all of it, can stay where they are
		var beside = new Block[made.Count][];
		bool OnlyForLayers( int i ) => made.Any( e => e.From.Any( x => x.Of == i ) ) && made.All( e => e.From.All( x => x.Of != i || e.Op == Op.Layer && e.From.Length == 1 && x.At == 0 && x.Length == made[i].Size ) );
		for ( var i = 0; i < made.Count; i++ )
		{
			if ( made[i].Op == Op.Lean ) continue;
			var (e, turn, rows, size) = (made[i], turns[i], made[i].Number, made[i].Size);
			var from = e.From.SelectMany( x => beside[x.Of] ?? [where[x.Of].Slice( x.At, x.Length )] ).ToArray();
			var sort = turn / Part == 1 ? "f32" : t;
			Thing New( int size, Block[] from, Func<V[], V> each = null, int rows = 0, int layer = -1, int? on = null, string of = null )
			{
				Things.Add( new( Things.Count, on ?? turn, size, of ?? sort, from, each, rows, layer ) );
				return Things[^1];
			}
			Block Table( int rows, int wide, Block a, Block b ) => New( rows * wide, [a, b], rows: rows ).Home;
			Block Total( Block x ) => Table( 1, 1, x, default );

			// If there are fewer of one than of the others, each of them does for several in a row
			Block Each( Func<V[], V> each, params Block[] of ) => New( of[0].Length, of.Select( x => x.Length == of[0].Length ? x : Table( x.Length, of[0].Length / x.Length, x, default ) ).ToArray(), each ).Home;

			// Several things side by side in one row
			Block Joined( IEnumerable<Block> parts, int on, string of )
			{
				var (row, at) = (New( from.Sum( x => x.Length ), [], on: on, of: of ).Home, 0);
				foreach ( var x in parts )
				{
					New( x.Length, [x], v => v[0], on: on, of: of ).Home = row.Slice( at, x.Length );
					at += x.Length;
				}
				return row;
			}
			switch ( e.Op )
			{
				case Op.See: where[i] = New( size, [] ).Home; break;
				case Op.Tanh: where[i] = Each( v => v[0].Tanh, from ); Things[^1].Slope = y => 1 - y * y; break;
				case Op.Sigmoid: where[i] = Each( v => v[0].Sigmoid, from ); Things[^1].Slope = y => y * (1 - y); break;
				case Op.Add: where[i] = Each( v => v[0] + v[1] * e.By, from ); break;
				case Op.Times: where[i] = Each( v => v[0] * v[1], from ); break;
				case Op.Multiply: where[i] = Table( rows, size / rows, from[0], Meet( from[0], from[1] ) ? Each( v => v[0], from[1] ) : from[1] ); break;
				case Op.Join: if ( OnlyForLayers( i ) ) beside[i] = from; else where[i] = Joined( from, turn, sort ); break;
				case Op.Norm or Op.Unit:
					var many = e.Op == Op.Norm ? size : 1;
					var off = e.Op == Op.Norm ? Each( v => v[0] - v[1] / many, from[0], Total( from[0] ) ) : from[0];
					where[i] = Each( v => v[0] / (v[1] / many + 1e-6).Root, off, Total( Each( v => v[0] * v[0], off ) ) );
					break;
				case Op.Softmax:
					var best = Total( from[0] );
					Things[best.Of].Largest = true;
					var likely = Each( v => (v[0] - v[1]).Exp, from[0], best );
					where[i] = Each( v => v[0] / v[1], likely, Total( likely ) );
					break;
				case Op.Layer:
					// It can go in from a few places, if they're cut so that they can be multiplied. Copying them side by side would take longer than that
					var apart = from.Length <= 4 && !from.Where( ( a, n ) => from.Skip( n + 1 ).Any( b => Meet( a, b ) ) ).Any() && from.Index().All( f => f.Item.At % along == 0 && (f.Index == from.Length - 1 || f.Item.Length % along == 0)
						&& Things[f.Item.Of] is { Repeats: false } y && (y.T == t || y.Each is not null && y.Home == f.Item) );
					if ( apart ) foreach ( var f in from ) Things[f.Of].T = t;
					where[i] = New( size, apart ? from : [Joined( from, turn - 1, t )], layer: own.IndexOf( e.Number ), of: t ).Home;
					break;
				case Op.Recall:
					where[i] = New( size, [], v => v[0] ).Home;
					Things[^1].Recalls = Memories.Count;
					Memories.Add( remembers );
					remembers += size;
					break;
				case Op.Remember: New( size, [from[1]], v => v[0] ).Keeps = Things[from[0].Of].Recalls; break;
			}
		}
		(Seen, Out, Mind) = (where[0], where[last], Things[where[last].Of].From);

		// What can be done together, and in what order
		var levels = new int[Things.Count];
		foreach ( var x in Things.Where( x => !x.IsRow ) )
		{
			var before = Things.Where( y => y.Id < x.Id && y.Turn == x.Turn && !y.IsRow ).ToArray();
			foreach ( var f in x.From )
				foreach ( var y in before.Where( y => y.Home.Of == f.Of && f.Length > 0 ) )
					levels[x.Id] = Math.Max( levels[x.Id], x.Each is not null && y.Each is not null && f == y.Home && f.Of == y.Id ? levels[y.Id] : levels[y.Id] + 1 );

			// Going back, no two of them can say how wrong the same number was at once, unless they're done together
			while ( before.Any( y => levels[y.Id] == levels[x.Id] && y.From.Any( a => x.From.Any( b => Meet( a, b ) && (a != b || x.Each is null || y.Each is null || x.Size != y.Size) ) ) ) ) levels[x.Id]++;
		}
		Run[][] all = Things.Where( x => !x.IsRow || x.IsLayer ).GroupBy( x => (x.Turn, Level: levels[x.Id], x.Each is null ? -x.Id - 1 : x.Size) ).Select( g => new Run( g.Key.Turn, g.Key.Level, g.ToArray() ) )
			.GroupBy( r => r.Turn ).OrderBy( g => g.Key ).Select( g => g.OrderBy( r => r.Level ).ToArray() ).ToArray();

		Parts = Enumerable.Range( 0, 3 ).Select( p => all.Where( r => r[0].Turn / Part == p ).ToArray() ).ToArray();

		// Whatever's wanted by anybody else is written down. Going back, whoever's first to say how wrong some of it was writes that down, and the others
		// add to it. If they don't agree on which parts there are, or there are gaps, it has to start from nothing
		var bytes = 0L;
		void Make( Dictionary<int, long> rooms, int id )
		{
			if ( (rooms != Values || !Things[id].Repeats) && rooms.TryAdd( id, bytes ) ) bytes += (long)Gpu.Up( Things[id].Size ) * most * Kernel.Bytes( Type( rooms, id ) );
		}
		foreach ( var id in Things.Where( x => x.IsRow ).Select( x => x.Id ).Concat( all.SelectMany( r => r ).SelectMany( r => r.From ).Select( f => f.Of ) ) ) Make( Values, id );
		Make( Wrongs, Out.Of );
		var blames = new List<(Run By, Block Of)>();
		foreach ( var r in all.Reverse().SelectMany( r => r.Reverse() ) )
		{
			// It only matters if it made a difference to somebody
			var matters = new HashSet<Thing>();
			foreach ( var x in r.All.Reverse() ) if ( Matters( x ) || matters.Any( y => y.From.Any( f => f.Of == x.Id ) ) ) matters.Add( x );
			foreach ( var f in matters.SelectMany( x => x.Blames ).Where( f => r.From.Contains( f ) && f.Of != Seen.Of ).Distinct() )
			{
				Make( Wrongs, f.Of );
				blames.Add( (r, f) );
			}
		}
		Bytes = bytes;
		Blames.UnionWith( blames );
		foreach ( var of in blames.GroupBy( b => b.Of.Of ).Where( g => g.Key != Out.Of ) )
		{
			var parts = of.GroupBy( b => b.Of ).ToArray();
			if ( Enumerable.Range( 0, Things[of.Key].Size ).All( i => parts.Count( p => i >= p.Key.At && i < p.Key.At + p.Key.Length ) == 1 ) ) Firsts.UnionWith( parts.Select( p => p.First() ) );
			else Untidy.Add( of.Key );
		}
	}

	/// <summary>What a row is kept as.</summary>
	public string Type( Dictionary<int, long> rooms, int id ) => rooms == Values ? Things[id].T : Things[id].Wrong;

	/// <summary>Whether going back only takes what it came to, which is written down.</summary>
	public bool Tells( Thing x ) => x.Slope is not null && Values.ContainsKey( x.Home.Of );

	/// <summary>Whether anything says how wrong it was.</summary>
	public bool Matters( Thing x ) => x.Keeps >= 0 || Wrongs.ContainsKey( x.Home.Of );
	static bool Meet( Block a, Block b ) => a.Of == b.Of && a.At < b.At + b.Length && b.At < a.At + a.Length;
}
