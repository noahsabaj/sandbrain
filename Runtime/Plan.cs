using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Everything a network can be made of. Whoever runs a <see cref="Plan"/> has to be able to do these and nothing else, and to teach one,
/// work back through each of them.
/// </summary>
public enum Op { See, Layer, Tanh, Sigmoid, Add, Times, Norm, Unit, Softmax, Multiply, Join, Recall, Remember, Lean }

/// <summary>Some of the numbers in a plan: everything one of its steps comes to, or part of that, as in x[..8] and x[8..].</summary>
public readonly record struct Block( int Of, int At, int Length )
{
	public Block Slice( int at, int length ) => at >= 0 && length > 0 && at + length <= Length ? new( Of, At + at, length ) : throw new ArgumentException( $"There are only {Length} numbers there" );
	internal bool Meets( Block other ) => Of == other.Of && At < other.At + other.Length && other.At < At + Length;
	public override string ToString() => $"#{Of}[{At}..{At + Length}]";
}

/// <summary>
/// How a network thinks, step by step, for one character at one moment. It's written once, as in <see cref="Usual"/>, and that's all it
/// takes: characters think by it, the trainer teaches by it, and it goes wherever the network goes. It finishes with a layer, which is what
/// they decide, and what that layer works from is what's on their mind.
/// </summary>
public sealed class Plan
{
	internal sealed record Entry( Op Op, Block[] From, int Size, int Number = 0, float By = 0f );
	internal readonly List<Entry> made = new();

	/// <summary>What sort of network it is, for people.</summary>
	public string Words { get; }

	public Plan( int sees, string words )
	{
		Words = words;
		Make( Op.See, sees );
	}

	Block Make( Op op, int size, Block[] from = null, int number = 0, float by = 0f )
	{
		from ??= [];
		foreach ( var x in from )
			if ( x.Of < 0 || x.Of >= made.Count || x.At < 0 || x.Length <= 0 || x.At + x.Length > made[x.Of].Size ) throw new ArgumentException( $"{op} needs {x}, and there's nothing there" );
		int a = from.Length > 0 ? from[0].Length : 0, b = from.Length > 1 ? from[1].Length : 0, all = from.Sum( x => x.Length );
		bool LikeAnother() => number == made.Count || (number >= 0 && number < made.Count && made[number] is { Op: Op.Layer } l && l.Size == size && l.From.Sum( x => x.Length ) == all);
		var right = op switch
		{
			Op.See or Op.Recall => from.Length == 0 && size > 0,
			Op.Layer => from.Length > 0 && size > 0 && LikeAnother(),
			Op.Add => from.Length == 2 && a == b && size == a,
			Op.Remember => from.Length == 2 && a == b && size == a && made[from[0].Of] is { Op: Op.Recall } r && r.Size == a && made.All( e => e.Op != Op.Remember || e.From[0].Of != from[0].Of ),
			Op.Lean => from.Length == 1 && size == a && made[from[0].Of].Op == Op.Layer,
			Op.Times => from.Length == 2 && (b == a || b == 1) && size == a,
			Op.Multiply => from.Length == 2 && number > 0 && a % number == 0 && b % (a / number) == 0 && size == number * (b / (a / number)),
			Op.Join => from.Length > 0 && size == all,
			_ => from.Length == 1 && size == a
		};
		if ( !right ) throw new ArgumentException( $"{op} can't make {size} numbers out of {string.Join( " and ", from.Select( x => x.Length ) )}" );
		made.Add( new( op, from, size, number, by ) );
		steps = null;
		return new( made.Count - 1, 0, size );
	}

	/// <summary>What the character sees.</summary>
	public Block Seen => new( 0, 0, made[0].Size );

	/// <summary>Numbers that each depend on all of these, with a weight for every pair. This is what learning changes.</summary>
	/// <param name="like">Use the same weights as another layer that's as big, as when thoughts go round the same loop a few times.</param>
	public Block Layer( Block[] from, int size, Block? like = null ) => Make( Op.Layer, size, from, like is { } l ? made[l.Of].Op == Op.Layer ? made[l.Of].Number : -1 : made.Count );
	public Block Layer( Block x, int size, Block? like = null ) => Layer( [x], size, like );

	public Block Tanh( Block x ) => Make( Op.Tanh, x.Length, [x] );
	public Block Sigmoid( Block x ) => Make( Op.Sigmoid, x.Length, [x] );

	/// <summary>a + b * by.</summary>
	public Block Add( Block a, Block b, float by = 1f ) => Make( Op.Add, a.Length, [a, b], by: by );

	/// <summary>Each of a times each of b, or all of them times the same if b is a single number.</summary>
	public Block Times( Block a, Block b ) => Make( Op.Times, a.Length, [a, b] );

	/// <summary>From a to b, as far as the gate says: 0 is all a, and 1 is all b.</summary>
	public Block Blend( Block a, Block b, Block gate ) => Add( a, Times( Add( b, a, -1f ), gate ) );

	/// <summary>The same numbers, measured from their average, and by how much they usually differ from it.</summary>
	public Block Norm( Block x ) => Make( Op.Norm, x.Length, [x] );

	/// <summary>The same numbers, all scaled so that their squares add up to 1.</summary>
	public Block Unit( Block x ) => Make( Op.Unit, x.Length, [x] );

	/// <summary>Chances that add up to 1.</summary>
	public Block Softmax( Block x ) => Make( Op.Softmax, x.Length, [x] );

	/// <summary>Two tables multiplied. The first has this many rows, and as many columns as the second has rows.</summary>
	public Block Multiply( Block a, Block b, int rows ) => Make( Op.Multiply, rows * b.Length * rows / Math.Max( 1, a.Length ), [a, b], rows );

	public Block Join( params Block[] all ) => Make( Op.Join, all.Sum( x => x.Length ), all );

	/// <summary>Layers of these sizes, one after another.</summary>
	public Block Hidden( Block x, params int[] sizes )
	{
		foreach ( var size in sizes ) x = Tanh( Layer( x, size ) );
		return x;
	}

	/// <summary>What was remembered the last time, or nothing but zeros if this is the first. It has to be told what to <see cref="Remember"/> for next time.</summary>
	public Block Recall( int size ) => Make( Op.Recall, size );
	public void Remember( Block recalled, Block now ) => Make( Op.Remember, recalled.Length, [recalled, now] );

	/// <summary>What's on its mind now, which it remembers. Each number has a gate, from 0 to keep it to 1 to replace it with something new.</summary>
	/// <param name="recalled">What it remembered.</param>
	/// <param name="from">What to go on from. That's the same, unless there's a reason to forget some of it.</param>
	public Block Rethink( Block seen, Block recalled, Block from ) => Rethink( seen, recalled, from, default );

	/// <summary>Use an additional input to the gate and proposal, such as another memory with a different time scale.</summary>
	public Block Rethink( Block seen, Block recalled, Block from, Block context )
	{
		var change = Layer( context.Length == 0 ? [seen, from] : [seen, from, context], recalled.Length * 2 );
		var (gate, idea) = (change[..recalled.Length], change[recalled.Length..]);
		var now = Blend( from, Tanh( idea ), Sigmoid( gate ) );
		Remember( recalled, now );
		Lean( gate );
		return now;
	}

	/// <summary>Have some of a layer's outputs start out leaning this far one way, whatever goes in. Without a number, they start as gates that open every so often: some nearly always, some once in a thousand times.</summary>
	public void Lean( Block x, float? by = null ) => Make( Op.Lean, x.Length, [x], by is null ? 1 : 0, by ?? 0f );

	/// <summary>
	/// Layers of these sizes, one after another. It can have a memory, see <see cref="Rethink"/>. And it can have pages of notes, for facts that change: small tables that are written to and read from by likeness.
	/// Something's kept under a key, and anything like that key brings it back. Writing under the same key again replaces what was there and
	/// leaves the rest alone, so "the kitchen's empty" can become "somebody's in the kitchen". (It's the gated delta rule.)
	/// </summary>
	/// <param name="sizes">What it sees, each hidden layer, and what it decides.</param>
	public static Plan Usual( int[] sizes, int memory = 0, int notes = 0 )
	{
		var p = new Plan( sizes[0], $"hidden layers of {string.Join( " and ", sizes[1..^1] )}, a memory of {memory} and {notes} pages of notes" );
		var x = p.Hidden( p.Seen, sizes[1..^1] );
		if ( memory == 0 && notes == 0 )
		{
			p.Layer( x, sizes[^1] );
			return p;
		}
		var mind = new List<Block> { x };
		if ( memory > 0 )
		{
			var was = p.Recall( memory );
			mind.Add( p.Rethink( x, was, was ) );
		}
		var orders = notes > 0 ? p.Layer( x, notes * Orders ) : default;
		for ( var page = 0; page < notes; page++ )
		{
			// What to look up, the key to write under, the note, how firmly to write it, and how much of the page to keep
			var o = orders.Slice( page * Orders, Orders );
			var (look, key, note, firmly, kept) = (p.Unit( o[..Width] ), p.Unit( o.Slice( Width, Width ) ), p.Tanh( o.Slice( Width * 2, Width ) ), p.Sigmoid( o.Slice( Width * 3, 1 ) ), p.Sigmoid( o.Slice( Width * 3 + 1, 1 ) ));
			var was = p.Recall( Width * Width );
			var there = p.Multiply( was, key, Width );
			var change = p.Times( p.Add( note, p.Times( there, kept ), -1f ), firmly );
			var now = p.Add( p.Times( was, kept ), p.Multiply( change, key, Width ) );
			p.Remember( was, now );
			mind.Add( p.Multiply( now, look, Width ) );

			// From a page that fades in four steps to one that lasts. They start out writing lightly
			var keeps = MathF.Pow( 0.5f, 1f / (4f * MathF.Pow( Longest / 4f, notes == 1 ? 1f : page / (notes - 1f) )) );
			p.Lean( o.Slice( Width * 3, 1 ), -1.5f );
			p.Lean( o.Slice( Width * 3 + 1, 1 ), MathF.Log( keeps / (1f - keeps) ) );
		}
		p.Layer( p.Join( mind.ToArray() ), sizes[^1] );
		return p;
	}

	/// <summary>How many numbers a key has, and a note, and how many it takes to say what to do with a page.</summary>
	const int Width = 16, Orders = Width * 3 + 2;

	/// <summary>The least that <see cref="Op.Norm"/> and <see cref="Op.Unit"/> take numbers to differ by, so that nothing's divided by zero.</summary>
	internal const float NormFloor = 1e-6f;

	/// <summary>How many steps the longest memories last to begin with.</summary>
	internal const float Longest = 1024f;

	// --- As text, so that it can go in a file ---

	public override string ToString() => string.Join( "; ", made.Select( e => string.Join( " ", new object[] { e.Op, e.Size, e.Number, e.By.ToString( CultureInfo.InvariantCulture ) }.Concat( e.From.Select( x => (object)x ) ) ) ) );

	public static Plan From( string text, string words )
	{
		Plan p = null;
		foreach ( var line in text.Split( "; " ) )
		{
			var w = line.Split( ' ' );
			var (op, size) = (Enum.Parse<Op>( w[0] ), int.Parse( w[1] ));
			if ( p is null ) p = new Plan( size, words );
			else p.Make( op, size, w[4..].Select( x => x.Split( ['#', '[', '.', ']'], StringSplitOptions.RemoveEmptyEntries ).Select( int.Parse ).ToArray() ).Select( x => new Block( x[0], x[1], x[2] - x[1] ) ).ToArray(), int.Parse( w[2] ), float.Parse( w[3], CultureInfo.InvariantCulture ) );
		}
		return p;
	}

	// --- Working out how to do it ---

	/// <summary>
	/// One thing to do. Blocks now say which row of numbers they're in. A layer with several inputs has a step for each, starting with the
	/// biases, and at the end it can go straight on to a tanh or a sigmoid.
	/// </summary>
	internal readonly record struct Step( Op Op, Block To, Block A, Block B = default, int Number = 0, float By = 0f, int First = 0, int Use = 0, bool Starts = false, bool Ends = false, Op Then = Op.See )
	{
		/// <summary>If it multiplies two tables, how many numbers are in a row of each of them. The second has as many rows as there are numbers in a row of the first.</summary>
		public (int, int) Across => (A.Length / Number, B.Length / (A.Length / Number));
	}

	/// <summary>What can be done for every moment at once, what has to wait for what's remembered from the moment before, and what comes after that.</summary>
	internal Step[][] Steps => Arrange().steps;
	Step[][] steps;

	/// <summary>How long each row of numbers is, and the size of every layer.</summary>
	internal int[] Rows => Arrange().rows;
	internal int[] SumSizes => Arrange().sumSizes;
	int[] sumSizes;
	internal (int From, int To)[] Layers => Arrange().layers;

	/// <summary>Where a layer's weights and biases start among all of them. Past the last layer, that's how many there are.</summary>
	internal int Start( int layer ) => Layers.Take( layer ).Sum( l => (l.From + 1) * l.To );

	/// <summary>Whether it thinks just as another one does.</summary>
	internal bool Same( Plan other ) => this == other || ToString() == other.ToString();
	int[] rows;
	(int, int)[] layers;

	/// <summary>Where what's remembered is, and what it's to be for the next time.</summary>
	internal (Block Was, Block Now)[] Kept => Arrange().kept;
	internal IEnumerable<(int Layer, Block Outputs, float? By)> Leans => made.Where( e => e.Op == Op.Lean ).Select( e => (Array.IndexOf( Own, made[e.From[0].Of].Number ), e.From[0], e.Number == 1 ? (float?)null : e.By) );
	(Block, Block)[] kept;

	/// <summary>Which of the layers have weights of their own. The others use those of one that came before.</summary>
	internal int[] Own => Enumerable.Range( 0, made.Count ).Where( i => made[i].Op == Op.Layer && made[i].Number == i ).ToArray();

	/// <summary>Whatever depends on what's remembered has to wait for it. If it also leads to what's remembered next, it has to go a moment at a time.</summary>
	internal static (bool[] Waits, bool[] Leads) Order( List<Entry> made )
	{
		var (waits, leads) = (new bool[made.Count], new bool[made.Count]);
		for ( var i = 0; i < made.Count; i++ ) waits[i] = made[i].Op is Op.Recall or Op.Remember || made[i].From.Any( x => waits[x.Of] );
		for ( var i = made.Count - 1; i >= 0; i-- ) if ( leads[i] |= made[i].Op == Op.Remember ) foreach ( var x in made[i].From ) leads[x.Of] = true;
		return (waits, leads);
	}

	/// <summary>How much there is to remember, what's on their mind, and what they decide. The last two are always a whole row.</summary>
	public int Remembers
	{
		get
		{
			int n = 0;
			foreach ( var e in made ) if ( e.Op == Op.Recall ) n += e.Size;
			return n;
		}
	}
	internal int Recalled => made.FindIndex( e => e.Op == Op.Recall );
	internal Block Mind { get { Arrange(); return mind; } }
	internal Block Out { get { Arrange(); return output; } }
	Block mind, output;

	// Compiling has local functions that capture variables. Keep the cache hit out of that scope,
	// otherwise inspecting the already-compiled graph creates a closure on every inference.
	Plan Arrange() => steps is null ? Compile() : this;

	Plan Compile()
	{
		var made = this.made.ToList();
		bool Is( int i, Op op ) => made[i].Op == op;
		var (last, own) = (made.FindLastIndex( e => e.Op < Op.Recall ), Own);
		if ( !Is( last, Op.Layer ) || made[last].Number != last ) throw new ArgumentException( "A plan has to finish with what's decided, all in one layer with weights of its own" );
		if ( made.Count( e => e.Op == Op.Recall ) > made.Count( e => e.Op == Op.Remember ) ) throw new ArgumentException( "Everything that's recalled needs something to Remember for the next time" );

		// Everything has a row of its own to begin with. But a layer that's only wanted for its tanh can be changed where it is, and what's
		// going to be joined to something can be put there straight away
		var where = made.Select( ( e, i ) => new Block( i, 0, e.Size ) ).ToList();
		Block At( Block x ) => where[x.Of] is var w && w.Of == x.Of ? x with { At = w.At + x.At } : At( new( w.Of, w.At + x.At, x.Length ) );
		int recalled = Recalled, held = 0;
		for ( var i = 0; i < made.Count; i++ )
		{
			if ( Is( i, Op.Recall ) ) (where[i], held) = (new( recalled, held, made[i].Size ), held + made[i].Size);
			if ( made[i].Op is not (Op.Tanh or Op.Sigmoid) ) continue;
			var x = made[i].From[0];
			if ( Is( x.Of, Op.Layer ) && !made.Where( ( e, n ) => n != i && e.Op != Op.Lean && e.From.Any( x.Meets ) ).Any() ) where[i] = x;
		}
		int Length( int row ) => row == recalled ? held : made[row].Size;
		bool IsWhole( Block x ) => x.At == 0 && x.Length == Length( x.Of ) && x.Of != recalled;

		// What's on their mind is always a whole row
		if ( made[last].From.Length > 1 || !IsWhole( At( made[last].From[0] ) ) )
		{
			made.Add( new( Op.Join, made[last].From, made[last].From.Sum( x => x.Length ) ) );
			where.Add( new( made.Count - 1, 0, made[^1].Size ) );
			mind = where[^1];
		}
		else mind = At( made[last].From[0] );
		output = where[last];
		var joined = new HashSet<(int, int)>();
		for ( var i = 0; i < made.Count; i++ )
			for ( int n = 0, at = 0; Is( i, Op.Join ) && n < made[i].From.Length; at += made[i].From[n++].Length )
				if ( At( made[i].From[n] ) is var x && IsWhole( x ) && x.Of != mind.Of && !Is( x.Of, Op.Join ) && !Is( x.Of, Op.See ) )
				{
					where[x.Of] = new( i, at, x.Length );
					joined.Add( (i, n) );
				}

		var (waits, leads) = Order( made );
		var all = new List<Step>[] { new(), new(), new() };
		var use = 0;
		for ( var i = 0; i < made.Count; i++ )
		{
			var (e, to, turn) = (made[i], At( new( i, 0, made[i].Size ) ), !waits[i] ? 0 : leads[i] ? 1 : 2);
			if ( e.Op == Op.Join )
				for ( int n = 0, at = 0; n < e.From.Length; at += e.From[n++].Length )
				{
					if ( !joined.Contains( (i, n) ) ) all[turn].Add( new( Op.Join, to.Slice( at, e.From[n].Length ), At( e.From[n] ) ) );
				}
			else if ( e.Op == Op.Layer )
			{
				// The inputs that don't have to wait go in first
				var (order, firsts) = (Enumerable.Range( 0, e.From.Length ).OrderBy( n => waits[e.From[n].Of] ).ToArray(), new int[e.From.Length]);
				for ( var n = 1; n < firsts.Length; n++ ) firsts[n] = firsts[n - 1] + e.From[n - 1].Length;
				foreach ( var n in order ) all[waits[e.From[n].Of] ? turn : 0].Add( new( Op.Layer, to, At( e.From[n] ), Number: Array.IndexOf( own, e.Number ), First: firsts[n], Use: use, Starts: n == order[0], Ends: n == order[^1] ) );
				use++;
			}
			else if ( (e.Op is Op.Tanh or Op.Sigmoid) && all[turn].Count > 0 && all[turn][^1] is { Op: Op.Layer, Ends: true, Then: Op.See } layer && layer.To == to ) all[turn][^1] = layer with { Then = e.Op };
			else if ( e.Op is > Op.See and < Op.Recall ) all[turn].Add( new( e.Op, to, At( e.From[0] ), e.From.Length > 1 ? At( e.From[1] ) : default, e.Number, e.By ) );
		}
		rows = made.Select( ( e, i ) => where[i].Of == i ? Length( i ) : 0 ).ToArray();
		layers = own.Select( i => (made[i].From.Sum( x => x.Length ), made[i].Size) ).ToArray();
		kept = made.Where( e => e.Op == Op.Remember ).Select( e => (At( e.From[0] ), At( e.From[1] )) ).ToArray();
		sumSizes = new int[use];
		foreach ( var part in all )
			foreach ( var s in part )
				if ( s.Starts ) sumSizes[s.Use] = Fast.Room( s.To.Length );
		steps = all.Select( x => x.ToArray() ).ToArray();
		return this;
	}
}
