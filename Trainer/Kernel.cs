using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace Sandbrain;

/// <summary>
/// A program for a graphics card, written by describing it: every sum with a <see cref="V"/> adds a line. Types are short names: f32, f16,
/// u8, u32, u64 and bool, and v:f32:4 for four at once. Operations go by their numbers in SPIR-V, since one of the two that write them down needs those anyway.
/// </summary>
abstract class Kernel
{
	/// <summary>A number in a program that isn't running yet.</summary>
	public readonly record struct V( Kernel K, uint Id, string T )
	{
		bool F => T[0] is 'f' or 'm' or 'v';
		public static V operator +( V a, V b ) => a.K.Do( a.T, a.F ? 129 : 128, a, b );
		public static V operator -( V a, V b ) => a.K.Do( a.T, a.F ? 131 : 130, a, b );
		public static V operator *( V a, V b ) => a.K.Do( a.T, a.F ? 133 : 132, a, b );
		public static V operator /( V a, V b ) => a.K.Do( a.T, a.F ? 136 : 134, a, b );
		public static V operator %( V a, V b ) => a.K.Do( a.T, 137, a, b );
		public static V operator <( V a, V b ) => a.K.Do( "bool", a.F ? 184 : 176, a, b );
		public static V operator >( V a, V b ) => b < a;
		public static V operator &( V a, V b ) => a.K.Do( "bool", 167, a, b );
		public static V operator -( V a ) => a.K.Do( a.T, 127, a );
		public static V operator +( V a, double b ) => a + a.K.Const( a.T, b );
		public static V operator *( V a, double b ) => a * a.K.Const( a.T, b );
		public static V operator /( V a, double b ) => a / a.K.Const( a.T, b );
		public static V operator %( V a, double b ) => a % a.K.Const( a.T, b );
		public static V operator <( V a, double b ) => a < a.K.Const( a.T, b );
		public static V operator >( V a, double b ) => a.K.Const( a.T, b ) < a;
		public static V operator -( double a, V b ) => b.K.Const( b.T, a ) - b;
		public static V operator /( double a, V b ) => b.K.Const( b.T, a ) / b;
		public V Is( double b ) => K.Do( "bool", F ? 180 : 170, this, K.Const( T, b ) );
		public V Or( V a, V b ) => K.Do( a.T, 169, this, a, b );
		public V Tanh => K.Do( T, Known + 21, this );
		public V Sigmoid
		{
			get
			{
				// Differentiate from the result even when the gate is recomputed.
				// For a very negative input, going through exp would multiply zero by infinity.
				int first = K.Here;
				var y = 1 / (K.Do( T, Known + 27, -this ) + 1);
				if ( K.Here > first )
				{
					K.tape.RemoveRange( first, K.Here - first );
					K.Remember( y, this, static value => value * (1 - value) );
				}
				return y;
			}
		}
		public V Exp => K.Do( T, Known + 27, this );
		public V Log => K.Do( T, Known + 28, this );
		public V Root => K.Do( T, Known + 31, this );
		public V Min( V b ) => K.Do( T, Known + 37, this, b );
		public V Max( V b ) => K.Do( T, Known + 40, this, b );
		public V Times( V b, V plus ) => K.Do( T, Known + 50, this, b, plus );
		public V As( string to ) => to == T || T.StartsWith( $"m:{to}:" ) || T == Four( to ) ? this : T[0] == 'v' ? K.Do( Four( to ), 115, this ) : K.Do( T[0] == 'm' ? $"m:{to}{T[T.IndexOf( ':', 2 )..]}" : to, (T[0], to[0]) switch { ('u', 'u') => 113, ('u', 'f') => 112, ('f', 'u') => 109, _ => 115 }, this );
	}
	/// <summary>Tanh and so on have numbers of their own, that start from here.</summary>
	protected const int Known = 1 << 16;

	/// <summary>Four of something, side by side.</summary>
	public static string Four( string t ) => $"v:{t}:4";

	/// <summary>The same number four times.</summary>
	public abstract V Spread( V x );

	/// <summary>Four numbers, put side by side.</summary>
	public abstract V Join( params V[] four );

	public static int Bytes( string t ) => t[0] == 'v' ? Bytes( t.Split( ':' )[1] ) : t switch { "u8" => 1, "f16" => 2, "u64" => 8, _ => 4 };

	public abstract V Const( string t, double x );
	protected abstract V Emit( string t, int op, V[] with );
	public V Do( string t, int op, params V[] with )
	{
		var made = Emit( t, op, with );
		if ( (t is "f32" or "v:f32:4") && op is >= 127 and not 169 ) tape.Add( (op, made, with) );
		return made;
	}

	// --- Working backwards ---

	readonly List<(int Op, V To, V[] From)> tape = new();

	/// <summary>Do every sum just as it's written, and never two at once. It's slower, and comes to the same on every card.</summary>
	public bool Exactly;

	/// <summary>How many sums it's done so far, to be able to come back to here.</summary>
	public int Here => tape.Count;

	/// <summary>How much something would change with any number, given how much it changes with what's come of it since then. If that's not at all, it's null.</summary>
	public Func<V, V?> Back( int since, IEnumerable<(V To, V Slope)> ends )
	{
		var slopes = new Dictionary<uint, V>();
		void Add( V x, Func<V> by ) { if ( !fixedOnes.Contains( x.Id ) ) slopes[x.Id] = slopes.TryGetValue( x.Id, out var before ) ? before + by() : by(); }
		foreach ( var (to, slope) in ends ) Add( to, () => slope );
		for ( var n = Here - 1; n >= since; n-- )
		{
			var (op, to, from) = tape[n];
			if ( !slopes.TryGetValue( to.Id, out var s ) ) continue;
			var (a, b) = (from[0], from[^1]);
			switch ( op )
			{
				case Remembered: Add( a, () => s * slopesOf[to.Id]( to ) ); break;
				case 129: Add( a, () => s ); Add( b, () => s ); break;
				case 131: Add( a, () => s ); Add( b, () => -s ); break;
				case 133: Add( a, () => s * b ); Add( b, () => s * a ); break;
				case 136: Add( a, () => s / b ); Add( b, () => -(s * to / b) ); break;
				case 127: Add( a, () => -s ); break;
				case Known + 21: Add( a, () => s * (1 - to * to) ); break;
				case Known + 27: Add( a, () => s * to ); break;
				case Known + 31: Add( a, () => s * 0.5 / to ); break;
				default: throw new NotSupportedException( $"There's no way back through {op}" );
			}
		}
		return x => slopes.TryGetValue( x.Id, out var s ) ? s : null;
	}
	protected readonly HashSet<uint> fixedOnes = new();

	/// <summary>A number that isn't looked up, because all that's wanted is how much something changes with it.</summary>
	public abstract V Unseen( string t );

	/// <summary>Something that was already worked out from a number, and how much it changes with that number, which it can tell by itself.</summary>
	public void Remember( V made, V from, Func<V, V> slope )
	{
		slopesOf[made.Id] = slope;
		tape.Add( (Remembered, made, [from]) );
	}
	const int Remembered = -1;
	readonly Dictionary<uint, Func<V, V>> slopesOf = new();

	// --- Everything else a program can do ---

	/// <summary>Wait for the rest of the group.</summary>
	public abstract void Meet();

	/// <summary>The numbers it was given, which group this is, and who this is in the group.</summary>
	public abstract V Given( int i );
	public V Number( int i ) => Do( "f32", 124, Given( i ).As( "u32" ) );
	public abstract V Group( int axis );
	public abstract V Index { get; }

	/// <summary>The number that's this far along from somewhere in memory, and changing it. Or that one and the next three.</summary>
	public abstract V Load( string t, V at, V i );
	public abstract void Store( V at, V i, V x );

	/// <summary>A number out of one of the tables that it's been given.</summary>
	public V Read( int given, V i ) => Load( "f32", Given( given ), i );

	/// <summary>Four that are next to each other, at once.</summary>
	public abstract V[] Load4( string t, V at, V i );

	/// <summary>Something that changes as it goes.</summary>
	public sealed record Var( Kernel K, uint Id, string T )
	{
		public V Now { get => K.Get( this ); set => K.Set( this, value ); }
	}
	public abstract Var Let( V start );
	protected abstract V Get( Var v );
	protected abstract void Set( Var v, V to );

	/// <summary>Do something for every so many up to this many, or only if something's so.</summary>
	public void Each( int count, int step, Action<V> what )
	{
		if ( count > step ) Loop( count, step, what );
		else what( Const( "u32", 0 ) );
	}
	protected abstract void Loop( int count, int step, Action<V> what );
	public abstract void If( V yes, Action what );
}

/// <summary>
/// Programs as SPIR-V, which any Vulkan driver takes. It also has the tensor cores, for tables of numbers: m:f16:2:64:128:0 is one of 64 rows and
/// 128 columns of f16 that a whole group shares (2), for the left of a multiplication (0). 1 is for the right, and 2 for what it comes to.
/// </summary>
sealed class Spirv : Kernel
{
	readonly List<uint> names = new(), types = new(), others = new();
	List<uint> body = new(), locals = new();
	readonly Dictionary<string, uint> known = new();
	readonly HashSet<uint> skills = [1, 11, 5345, 5347];
	readonly HashSet<string> extras = new();
	readonly uint main, library, pushed, group, index;
	readonly int together;
	uint last;

	public Spirv( int gives, int together )
	{
		(this.together, main, library) = (together, ++last, ++last);
		var (each, many) = (Type( "u64" ), Const( "u32", gives ).Id);
		Put( types, 28, ++last, each, many );
		var array = last;
		Put( types, 30, ++last, array );
		var all = last;
		Put( names, 71, array, 6, 8 );
		Put( names, 71, all, 2 );
		Put( names, 72, all, 0, 35, 0 );
		uint Global( uint type, uint where )
		{
			var pointer = Pointer( type, where );
			Put( types, 59, pointer, ++last, where );
			return last;
		}
		pushed = Global( all, 9 );
		Put( names, 71, group = Global( Type( "v:u32:3" ), 1 ), 11, 26 );
		Put( names, 71, index = Global( Type( "u32" ), 1 ), 11, 29 );
	}

	static void Put( List<uint> to, int op, params uint[] words )
	{
		to.Add( (uint)(words.Length + 1) << 16 | (uint)op );
		to.AddRange( words );
	}
	uint Pointer( uint type, uint where )
	{
		if ( known.TryGetValue( $"*{type}:{where}", out var p ) ) return p;
		Put( types, 32, ++last, where, type );
		return known[$"*{type}:{where}"] = last;
	}
	uint Type( string t )
	{
		if ( known.TryGetValue( t, out var id ) ) return id;
		var part = t.Split( ':' );
		uint New( int op, params uint[] w )
		{
			Put( types, op, [++last, .. w] );
			return known[t] = last;
		}
		switch ( part[0] )
		{
			case "void": return New( 19 );
			case "bool": return New( 20 );
			case "u8": skills.UnionWith( [39, 4448] ); return New( 21, 8, 0 );
			case "u32": return New( 21, 32, 0 );
			case "u64": return New( 21, 64, 0 );
			case "f32": return New( 22, 32 );
			case "f16": skills.UnionWith( [9, 4433] ); return New( 22, 16 );
			case "v": return New( 23, Type( part[1] ), uint.Parse( part[2] ) );
			case "m":
				skills.Add( 6022 );
				extras.Add( "SPV_KHR_cooperative_matrix" );
				return New( 4456, [Type( part[1] ), .. part[2..].Select( n => Const( "u32", int.Parse( n ) ).Id )] );
		}
		throw new ArgumentException( t );
	}

	public override V Const( string t, double x )
	{
		if ( t[0] == 'm' ) return Do( t, 80, Const( t.Split( ':' )[1], x ) );
		if ( t[0] == 'v' )
		{
			var four = Spread( Const( t.Split( ':' )[1], x ) );
			fixedOnes.Add( four.Id );
			return four;
		}
		if ( known.TryGetValue( $"{t}={x:R}", out var id ) ) return new( this, id, t );
		var type = Type( t );
		uint[] value = t switch { "u32" => [(uint)x], "u64" => [(uint)(ulong)x, (uint)((ulong)x >> 32)], "f32" => [BitConverter.SingleToUInt32Bits( (float)x )], _ => [BitConverter.HalfToUInt16Bits( (Half)x )] };
		Put( types, 43, [type, ++last, .. value] );
		fixedOnes.Add( last );
		return new( this, known[$"{t}={x:R}"] = last, t );
	}
	uint Say( uint type, int op, params uint[] words )
	{
		Put( body, op, [type, ++last, .. words] );
		if ( Exactly && op is (>= 127 and <= 136) or 12 ) Put( names, 71, last, 42 );
		return last;
	}
	V Say( string t, int op, params uint[] words ) => new( this, Say( Type( t ), op, words ), t );
	protected override V Emit( string t, int op, V[] with ) => op >= Known ? Say( t, 12, [library, (uint)(op - Known), .. with.Select( v => v.Id )] ) : Say( t, op, with.Select( v => v.Id ).ToArray() );

	public override V Spread( V x ) => Join( x, x, x, x );
	public override V Join( params V[] four ) => Say( Four( four[0].T ), 80, [.. four.Select( x => x.Id )] );
	public override V Unseen( string t ) => new( this, ++last, t );
	public override V Given( int i ) => Say( "u64", 61, Say( Pointer( Type( "u64" ), 9 ), 65, pushed, Const( "u32", 0 ).Id, Const( "u32", i ).Id ) );
	public override V Group( int axis ) => Say( "u32", 81, Say( Type( "v:u32:3" ), 61, group ), (uint)axis );
	public override V Index => Say( "u32", 61, index );

	public override void Meet() => Put( body, 224, Const( "u32", 2 ).Id, Const( "u32", 2 ).Id, Const( "u32", 0x6048 ).Id );

	uint Place( string t, V at, V i, int each ) => Say( Pointer( Type( t ), 5349 ), 120, (at + i.As( "u64" ) * each).Id );
	public override V Load( string t, V at, V i ) => Say( t, 61, Place( t, at, i, Bytes( t ) ), 34, (uint)Bytes( t ) );
	public override void Store( V at, V i, V x ) => Put( body, 62, Place( x.T, at, i, Bytes( x.T ) ), x.Id, 34, (uint)Bytes( x.T ) );
	public override V[] Load4( string t, V at, V i )
	{
		var four = Say( $"v:{t}:4", 61, Place( $"v:{t}:4", at, i, Bytes( t ) ), 34, (uint)Bytes( t ) * 4 );
		return [.. Enumerable.Range( 0, 4 ).Select( n => Say( t, 81, four.Id, (uint)n ) )];
	}

	public override Var Let( V start )
	{
		var pointer = Pointer( Type( start.T ), 7 );
		Put( locals, 59, pointer, ++last, 7 );
		var made = new Var( this, last, start.T );
		Set( made, start );
		return made;
	}
	protected override V Get( Var v ) => Say( v.T, 61, v.Id );
	protected override void Set( Var v, V to ) => Put( body, 62, v.Id, to.Id );

	protected override void Loop( int count, int step, Action<V> what )
	{
		var i = Let( Const( "u32", 0 ) );
		var (top, test, inner, next, end) = (++last, ++last, ++last, ++last, ++last);
		Put( body, 249, top );
		Put( body, 248, top );
		// The driver would write a loop out in full if it could, and take half a minute over it. Whatever's worth writing out already is
		Put( body, 246, end, next, 2 );
		Put( body, 249, test );
		Put( body, 248, test );
		var now = i.Now;
		Put( body, 250, (now < count).Id, inner, end );
		Put( body, 248, inner );
		what( now );
		Put( body, 249, next );
		Put( body, 248, next );
		i.Now = now + step;
		Put( body, 249, top );
		Put( body, 248, end );
	}
	public override void If( V yes, Action what )
	{
		var (then, end) = (++last, ++last);
		Put( body, 247, end, 0 );
		Put( body, 250, yes.Id, then, end );
		Put( body, 248, then );
		what();
		Put( body, 249, end );
		Put( body, 248, end );
	}

	// --- The tensor cores ---

	/// <summary>A piece of a table in memory, with this far from one row to the next, or from one column to the next if it's on its side.</summary>
	public V LoadPiece( string m, V at, V i, int apart, bool turned = false )
	{
		var t = m.Split( ':' )[1];
		return Say( m, 4457, Place( t, at, i, Bytes( t ) ), Const( "u32", turned ? 1 : 0 ).Id, Const( "u32", apart ).Id, 34, 16 );
	}
	public void StorePiece( V at, V i, V x, int apart, bool turned = false )
	{
		var t = x.T.Split( ':' )[1];
		Put( body, 4458, Place( t, at, i, Bytes( t ) ), x.Id, Const( "u32", turned ? 1 : 0 ).Id, Const( "u32", apart ).Id, 34, 16 );
	}

	/// <summary>Do something with every number in a piece, each by itself. That's a small program of its own, and all it can use is the number and constants.</summary>
	public V Map( V piece, Func<V, V> what )
	{
		var t = piece.T.Split( ':' )[1];
		var (number, whole) = (Type( t ), Type( "u32" ));
		if ( !known.TryGetValue( $"does:{t}", out var kind ) )
		{
			Put( types, 33, kind = ++last, number, whole, whole, number );
			known[$"does:{t}"] = kind;
		}
		var (ours, theirs) = (body, locals);
		(body, locals) = (new(), new());
		var (does, row, column, given, start) = (++last, ++last, ++last, ++last, ++last);
		var made = what( new( this, given, t ) );
		Put( others, 54, number, does, 0, kind );
		Put( others, 55, whole, row );
		Put( others, 55, whole, column );
		Put( others, 55, number, given );
		Put( others, 248, start );
		others.AddRange( locals );
		others.AddRange( body );
		Put( others, 254, made.Id );
		Put( others, 56 );
		(body, locals) = (ours, theirs);
		skills.Add( 5432 );
		extras.Add( "SPV_NV_cooperative_matrix2" );
		return Say( piece.T, 5369, piece.Id, does );
	}

	/// <summary>a times b, plus c.</summary>
	public V Multiply( V a, V b, V c ) => Do( c.T, 4459, a, b, c );

	/// <summary>All of it, ready to give to a driver.</summary>
	public uint[] Words()
	{
		var (nothing, start) = (Type( "void" ), ++last);
		Put( types, 33, start, nothing );
		static uint[] Letters( string s )
		{
			var w = new uint[s.Length / 4 + 1];
			for ( var i = 0; i < s.Length; i++ ) w[i / 4] |= (uint)s[i] << i % 4 * 8;
			return w;
		}
		var all = new List<uint> { 0x07230203, 0x10600, 0, 0, 0 };
		foreach ( var s in skills ) Put( all, 17, s );
		foreach ( var e in extras ) Put( all, 10, Letters( e ) );
		Put( all, 11, [library, .. Letters( "GLSL.std.450" )] );
		Put( all, 14, 5348, 3 );
		Put( all, 15, [5, main, .. Letters( "main" ), pushed, group, index] );
		Put( all, 16, main, 17, (uint)together, 1, 1 );
		all.AddRange( names );
		all.AddRange( types );
		Put( all, 54, nothing, main, 0, start );
		Put( all, 248, ++last );
		all.AddRange( locals );
		all.AddRange( body );
		Put( all, 253 );
		Put( all, 56 );
		all.AddRange( others );
		all[3] = last + 1;
		return all.ToArray();
	}
}

/// <summary>Programs as text for a Mac.</summary>
sealed class MetalText( int together ) : Kernel
{
	readonly StringBuilder text = new();
	uint last;
	public int Together => together;

	public static string Type( string t ) => t switch { "f32" => "float", "f16" => "half", "u8" => "uchar", "u32" => "uint", "u64" => "ulong", "v:f32:4" => "float4", "v:f16:4" => "half4", _ => t };
	public override V Join( params V[] four ) => Say( Four( four[0].T ), $"{Type( Four( four[0].T ) )}( {string.Join( ", ", four.Select( x => $"v{x.Id}" ) )} )" );
	public override V Spread( V x ) => Say( Four( x.T ), $"{Type( Four( x.T ) )}( v{x.Id} )" );
	public override V Unseen( string t ) => new( this, ++last, t );
	V Say( string t, string what )
	{
		text.AppendLine( $"{Type( t )} v{++last} = {what};" );
		return new( this, last, t );
	}
	public override V Const( string t, double x )
	{
		var made = Say( t, FormattableString.Invariant( $"{Type( t )}({x:R})" ) );
		fixedOnes.Add( made.Id );
		return made;
	}
	public override void Meet() => Write( "threadgroup_barrier( mem_flags::mem_device );" );
	protected override V Emit( string t, int op, V[] with )
	{
		var (a, b, c) = ($"v{with[0].Id}", $"v{with[^1].Id}", with.Length > 2 ? $"v{with[1].Id}" : "");
		return Say( t, op switch
		{
			128 or 129 => $"{a} + {b}", 130 or 131 => $"{a} - {b}", 132 or 133 => $"{a} * {b}", 134 or 136 => $"{a} / {b}", 137 => $"{a} % {b}",
			176 or 184 => $"{a} < {b}", 170 or 180 => $"{a} == {b}", 167 => $"{a} && {b}", 127 => $"-{a}", 169 => $"{a} ? {c} : {b}", 124 => $"as_type<{Type( t )}>( {a} )", 112 or 113 or 115 => $"{Type( t )}( {a} )",
			Known + 21 => $"precise::tanh( {a} )", Known + 27 => $"exp( {a} )", Known + 28 => $"log( {a} )", Known + 31 => $"sqrt( {a} )", Known + 37 => $"min( {a}, {b} )", Known + 50 => $"fma( {a}, {c}, {b} )", Known + 40 => $"max( {a}, {b} )",
			188 or 178 => $"{a} <= {b}", 190 or 174 => $"{a} >= {b}", 182 or 171 => $"{a} != {b}", 166 => $"{a} || {b}", 168 => $"!{a}", 198 => $"{a} ^ {b}", 194 => $"{a} >> {b}", 109 => $"{Type( t )}( {a} )",
			Known + 2 => $"rint( {a} )", Known + 4 => $"fabs( {a} )",
			_ => throw new ArgumentException( $"There's no {op} on a Mac" )
		} );
	}
	public override V Given( int i ) => Say( "u64", $"given[{i}]" );
	public override V Group( int axis ) => Say( "u32", $"group[{axis}]" );
	public override V Index => Say( "u32", "index" );
	public override V Load( string t, V at, V i ) => Say( t, t[0] == 'v' ? $"*(device {Type( t )}*)((device {Type( t.Split( ':' )[1] )}*)v{at.Id} + v{i.Id})" : $"((device {Type( t )}*)v{at.Id})[v{i.Id}]" );
	public override void Store( V at, V i, V x ) => Write( x.T[0] == 'v' ? $"*(device {Type( x.T )}*)((device {Type( x.T.Split( ':' )[1] )}*)v{at.Id} + v{i.Id}) = v{x.Id};" : $"((device {Type( x.T )}*)v{at.Id})[v{i.Id}] = v{x.Id};" );
	public override V[] Load4( string t, V at, V i )
	{
		var four = ++last;
		Write( $"{Type( t )}4 v{four} = *(device {Type( t )}4*)((device {Type( t )}*)v{at.Id} + v{i.Id});" );
		return [.. Enumerable.Range( 0, 4 ).Select( n => Say( t, $"v{four}[{n}]" ) )];
	}
	public override Var Let( V start ) => new( this, Say( start.T, $"v{start.Id}" ).Id, start.T );
	protected override V Get( Var v ) => Say( v.T, $"v{v.Id}" );
	protected override void Set( Var v, V to ) => Write( $"v{v.Id} = v{to.Id};" );
	protected override void Loop( int count, int step, Action<V> what )
	{
		var i = new V( this, ++last, "u32" );
		Write( $"for ( uint v{i.Id} = 0; v{i.Id} < {count}; v{i.Id} += {step} ) {{" );
		what( i );
		Write( "}" );
	}
	public override void If( V yes, Action what )
	{
		Write( $"if ( v{yes.Id} ) {{" );
		what();
		Write( "}" );
	}

	/// <summary>A number that something else worked out.</summary>
	public V Raw( string t, string what ) => Say( t, what );

	/// <summary>Anything there's only here.</summary>
	public void Write( string line ) => text.AppendLine( line );
	public override string ToString() => $$"""
		{{(Exactly ? "#pragma METAL fp contract( off )" : "")}}
		#include <metal_stdlib>
		#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
		using namespace metal;
		using namespace mpp::tensor_ops;
		kernel void run( constant ulong* given [[buffer( 0 )]], uint3 group [[threadgroup_position_in_grid]], uint index [[thread_index_in_threadgroup]] )
		{
		{{text}}
		}
		""";
}
