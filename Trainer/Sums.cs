using System;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

/// <summary>The program that nearly all of the time goes into: two tables multiplied, for tables of any size.</summary>
static class Sums
{
	const int Tile = Gpu.Tile;

	/// <summary>
	/// c = a b, where each group does one tile of c. Numbers are kept as t, which is f16 or f32. Sixteen bits are several times as quick, and
	/// make every slope wrong by about a thousandth. It can add to what's in c already, and it can start from something that's the same for every
	/// row, or add up a's rows into it. It's given where a, b, c and that are, and goes tiles across, tiles down, and parts.
	/// </summary>
	/// <param name="k">A program for <see cref="Together"/> to go through at once.</param>
	/// <param name="deep">How many numbers are between them, in each part.</param>
	/// <param name="aTurned">Whether a is on its side.</param>
	/// <param name="gives">What c is kept as.</param>
	/// <param name="biases">Whether to start from what's in the last place.</param>
	/// <param name="totals">Whether to add up a's rows there.</param>
	/// <param name="down">How many rows there are in a tile of c. Only something that's just for this can do other tiles than the usual ones, and depths that aren't a multiple of them.</param>
	/// <param name="across">And how many columns.</param>
	/// <param name="after">How many rows and columns others are doing.</param>
	/// <param name="teams">On a Mac, how many times 32 threads there are in a group.</param>
	/// <param name="more">Where a goes on, if it's in several places.</param>
	/// <param name="also">On a Mac, something to do with each number while it's at hand: it gets the row and column in this tile, and the number, and says what to write down, if anything. Writing takes longer than all of the sums.</param>
	/// <param name="tile">The same for the tensor cores, which do it with a whole tile.</param>
	/// <param name="within">If it's only part of a program: where everything is, and the first row and column of this tile.</param>
	/// <param name="apart">How far it is from one part's c to the next. Cutting what's between them into parts gives the whole card something to do.</param>
	public static void Multiply( Gpu gpu, Kernel k, string t, int deep, int aWide, bool aTurned, int bWide, bool bTurned, int cWide, string gives, bool biases = false, bool adds = false, bool totals = false, int apart = 0, int down = Tile, int across = Tile, (int Row, int Column) after = default, (V A, V B, V C, V Extra, V Row, V Column)? within = null, int teams = 4, (V A, int Wide, int Deep)[] more = null, Func<V, V, V, V?> also = null, Func<Spirv, V, V?> tile = null )
	{
		const int Part = 8, Step = 64, Span = 256;
		var (a, b, c, extra, row, column) = within ?? (k.Given( 0 ), k.Given( 1 ), k.Given( 2 ), k.Given( 3 ), k.Group( 1 ) * down + after.Row, k.Group( 0 ) * across + after.Column);
		V At( V r, V d, int wide, bool turned ) => turned ? d * wide + r : r * wide + d;
		var (first, from) = within is null ? (k.Group( 2 ) * deep, k.Group( 2 ) * apart) : (k.Const( "u32", 0 ), k.Const( "u32", 0 ));
		if ( k is Spirv s && gpu.Multiplies( t ) )
		{
			string Sort( string of, int high, int along, int use ) => $"m:{of}:2:{high}:{along}:{use}";
			var start = from + row * cWide + column;
			var count = totals ? k.Let( s.LoadPiece( Sort( "f32", down, 16, 2 ), extra, from + row, aWide, true ) ) : null;
			var total = k.Let( biases ? s.LoadPiece( Sort( "f32", down, across, 2 ), extra, column, 0 ) : adds ? s.LoadPiece( Sort( gives, down, across, 2 ), c, start, cWide ).As( "f32" ) : k.Const( Sort( "f32", down, across, 2 ), 0 ) );

			// A few at a time in 16 bits, which is twice as quick, and then all together in 32
			void Some( V start, int length, V a, int aWide, int past )
			{
				var some = k.Const( Sort( t, down, across, 2 ), 0 );
				for ( var d = start; length > 0; length -= Step, d += Step )
				{
					var step = Math.Min( length, Step );
					var x = s.LoadPiece( Sort( t, down, step, 0 ), a, At( row, d, aWide, aTurned ), aWide, aTurned );
					some = s.Multiply( x, s.LoadPiece( Sort( t, step, across, 1 ), b, At( column, d + past, bWide, !bTurned ), bWide, bTurned ), some );
					if ( totals ) k.If( k.Group( 0 ).Is( 0 ), () => count.Now = s.Multiply( x, k.Const( Sort( t, step, 16, 1 ), 1 ), count.Now ) );
				}
				total.Now += some.As( "f32" );
			}
			var past = 0;
			foreach ( var (from_, wide, length) in new[] { (a, aWide, deep) }.Concat( more ?? [] ) )
			{
				var (whole, at) = (length / Span * Span, past);
				if ( whole > 0 ) k.Each( whole, Span, start => Some( first + start, Span, from_, wide, at ) );
				if ( length > whole ) Some( first + whole, length - whole, from_, wide, at );
				past += length;
			}
			var made = total.Now;
			if ( (tile is null ? made : tile( s, made )) is { } keeps ) s.StorePiece( c, start, keeps.As( gives ), cWide );
			if ( totals ) k.If( k.Group( 0 ).Is( 0 ), () => s.StorePiece( extra, from + row, count.Now, aWide, true ) );
		}
		else if ( k is MetalText m )
		{
			// Apple's own multiplication. Its sizes go across and then down
			string Table( string name, V at, V i, int wide, int w, int h ) => $"auto {name} = tensor<device {MetalText.Type( t )}, extents<int, {w}, {h}>, tensor_inline>( (device {MetalText.Type( t )}*)v{at.Id} + v{i.Id}, extents<int, {w}, {h}>(), array<int, 2>{{ 1, {wide} }} );";
			m.Write( "{" );
			var pieces = new[] { (A: a, Wide: aWide, Deep: deep) }.Concat( more ?? [] ).ToArray();
			var at = 0;
			foreach ( var (n, p) in pieces.Index() )
			{
				m.Write( Table( $"a{n}", p.A, At( row, first, p.Wide, aTurned ), p.Wide, aTurned ? down : p.Deep, aTurned ? p.Deep : down ) );
				m.Write( Table( $"b{n}", b, At( column, first + at, bWide, !bTurned ), bWide, bTurned ? p.Deep : across, bTurned ? across : p.Deep ) );
				at += p.Deep;
			}
			const string Every = """
				#pragma clang loop unroll( full )
				for ( ushort i = 0; i < sum.get_capacity(); i++ ) if ( sum.is_valid_element( i ) )
				{
					auto at = sum.get_multidimensional_index( i );
				""";
			var cell = $"((device {MetalText.Type( gives )}*)v{c.Id})[v{(from + row * cWide + column).Id} + at[1] * {cWide} + at[0]]";
			m.Write( $$"""
				matmul2d<matmul2d_descriptor( {{down}}, {{across}}, {{(pieces.Length == 1 ? $"{deep}" : "static_cast<int>( dynamic_extent )")}}, {{(aTurned ? "true" : "false")}}, {{(bTurned ? "true" : "false")}}, false, matmul2d_descriptor::mode::multiply_accumulate ), execution_simdgroups<{{teams}}>> multiply;
				auto sum = multiply.get_destination_cooperative_tensor<decltype( a0 ), decltype( b0 ), float>();
				{{Every}} sum[i] = {{(biases ? $"((device float*)v{extra.Id})[v{column.Id} + at[0]]" : adds ? cell : "0")}}; }
				{{string.Join( "\n", pieces.Select( ( _, n ) => $"multiply.run( a{n}, b{n}, sum );" ) )}}
				{{Every}}
				""" );
			var made = m.Raw( "f32", "sum[i]" );
			if ( (also is null ? made : also( m.Raw( "u32", "at[1]" ), m.Raw( "u32", "at[0]" ), made )) is { } keeps ) m.Write( $"{cell} = v{keeps.Id};" );
			m.Write( "}\n}" );
		}
		else
		{
			// Any card can do this. Everybody in the group has 8 rows of the answer, and 8 columns
			(row, column) = (row + k.Index / Part * Part, column + k.Index % Part * Part);
			var each = Enumerable.Range( 0, Part ).ToArray();
			var total = each.Select( r => each.Select( o => k.Let( biases ? k.Load( "f32", extra, column + o ) : adds ? k.Load( gives, c, from + (row + r) * cWide + column + o ).As( "f32" ) : k.Const( "f32", 0 ) ) ).ToArray() ).ToArray();
			var count = each.Select( r => totals ? k.Let( k.Load( "f32", extra, from + row + r ) ) : null ).ToArray();

			// 8 rows, and the next four numbers in each of them, fetched four at a time
			V[][] Some( V at, V r, V d, int wide, bool turned )
			{
				V[] Four( V i ) => k.Load4( t, at, i ).Select( x => x.As( "f32" ) ).ToArray();
				if ( !turned ) return each.Select( j => Four( (r + j) * wide + d ) ).ToArray();
				var got = Enumerable.Range( 0, 4 ).Select( i => Four( (d + i) * wide + r ).Concat( Four( (d + i) * wide + r + 4 ) ).ToArray() ).ToArray();
				return each.Select( j => got.Select( x => x[j] ).ToArray() ).ToArray();
			}
			var past = 0;
			foreach ( var (from_, wide, length) in new[] { (a, aWide, deep) }.Concat( more ?? [] ) )
			{
				var at = past;
				k.Each( length, 4, d =>
				{
					var (x, y) = (Some( from_, row, first + d, wide, aTurned ), Some( b, column, first + d + at, bWide, !bTurned ));
					foreach ( var r in each )
					{
						foreach ( var o in each ) total[r][o].Now = x[r].Zip( y[o] ).Aggregate( total[r][o].Now, ( sum, both ) => both.First.Times( both.Second, sum ) );
						if ( totals ) count[r].Now = x[r].Aggregate( count[r].Now, ( sum, one ) => sum + one );
					}
				} );
				past += length;
			}
			foreach ( var r in each ) foreach ( var o in each ) k.Store( c, from + (row + r) * cWide + column + o, total[r][o].Now.As( gives ) );
			if ( totals ) k.If( k.Group( 0 ).Is( 0 ), () => k.If( (k.Index % Part).Is( 0 ), () => { foreach ( var r in each ) k.Store( extra, from + row + r, count[r].Now ); } ) );
		}
	}

	/// <summary>
	/// Add up the rows of a table, for the first of its parts, and the next, and so on. Each group does a tile of its columns: everybody has four of them,
	/// and an eighth of the rows, and then those with the first eighth add up all eight. It's given the table and where that goes, and tiles and parts.
	/// </summary>
	public static void Total( Kernel k, string t, int deep, int wide, int apart )
	{
		const int Share = 8, Side = Tile / 4, Next = 4;
		var (mine, share, four, none) = (k.Group( 0 ) * Tile + k.Index % Side * 4, k.Index / Side, Kernel.Four( "f32" ), k.Const( "u32", 0 ));
		var count = k.Let( k.Const( four, 0 ) );
		k.Each( deep / Share, Next, d =>
		{
			var some = Enumerable.Range( 0, Next ).Select( n => k.Load( Kernel.Four( t ), k.Given( 0 ), (k.Group( 2 ) * deep + (d + n) * Share + share) * wide + mine ) ).ToArray();
			foreach ( var x in some ) count.Now += x.As( "f32" );
		} );
		V Place( V row ) => k.Given( 1 ) + (k.Group( 2 ) * apart + row * wide + mine).As( "u64" ) * 4;
		k.Store( Place( share + 1 ), none, count.Now );
		k.Meet();
		k.If( share.Is( 0 ), () =>
		{
			for ( var n = 1; n < Share; n++ ) count.Now += k.Load( four, Place( k.Const( "u32", n + 1 ) ), none );
			k.Store( Place( none ), none, count.Now + k.Load( four, Place( none ), none ) );
		} );
	}

	/// <summary>How many go through it together.</summary>
	public static int Together( Gpu gpu, string t ) => gpu.Multiplies( t ) && gpu is Metal ? 128 : Tile;
}
