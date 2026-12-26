using System;
using System.Linq;

namespace Sandbrain;

public sealed partial class Ppo
{
	/// <summary>
	/// Grow one learner without changing the original controls. Copies the recurrent lanes, value
	/// function, scaling and optimizer moments of a feedback policy. Only new paths are initialized.
	/// New features start disconnected from all old outputs. They receive gradients as training resumes.
	/// An optional output map assigns each new score the sum of a group of old scores.
	/// Use a Cartesian product to preserve the starting action distribution when coupling controls.
	/// </summary>
	public static Ppo GrowFeedback( byte[] kept, Kind larger, int seed, int stretch = 64, int[][] logits = null )
	{
		var source = NeuralNet.Load( kept );
		if ( source.Rules != larger.Rules || Parts.Difference( source.Sees, larger.Sees ) != null ||
			(logits == null && !source.Decides.SequenceEqual( larger.Decides.Take( source.Decides.Count() ) )) )
			throw new ArgumentException( "Keep the same rules, inputs and leading controls." );
		if ( logits != null && (logits.Length != larger.Decides.Total || logits.Any( r => r == null ||
			r.Any( i => (uint)i >= source.Decides.Total ) || r.Distinct().Count() != r.Length )) )
			throw new ArgumentException( "Supply a set of original logit indices for every new score." );
		static (int First, int Second, int Memory, bool Dynamic) Read( Plan p )
		{
			var l = p.Layers;
			if ( l.Length is not (4 or 5) || p.Remembers <= 0 )
				throw new ArgumentException( "Expected a single feedback bank." );
			int x = p.Seen.Length, a = l[0].To, b = l[1].To, m = p.Remembers, y = p.Out.Length;
			var expected = l.Length == 4 ? Temporal.Feedback( x, a, b, m, y ) : Plastic.Programmed( x, a, b, m, y );
			// Initialization offsets never participate in inference.
			static string Body( Plan graph ) => string.Join( ";", graph.ToString().Split( "; " ).Where( t => !t.StartsWith( "Lean ", StringComparison.Ordinal ) ) );
			if ( Body( expected ) != Body( p ) ) throw new ArgumentException( "Unexpected feedback topology." );
			return (a, b, m, l.Length == 5);
		}
		var (x, y, memory, dynamic) = Read( source.Plan );
		var (u, v, width, programmed) = Read( larger.Plan );
		if ( x > u || y > v || memory > width || dynamic && !programmed || larger.Hidden is not { Length: 2 }
			|| larger.Hidden[0] != u || larger.Hidden[1] != v )
			throw new ArgumentException( "Expand the hidden sizes and memory without shrinking the readout." );
		var original = new Kind { Name = larger.Name, Rules = source.Rules, Sees = source.Sees,
			Decides = source.Decides, Plan = source.Plan, Hidden = [x, y], Memory = memory };
		var old = new Ppo( original, seed );
		old.Resume( kept );
		var grown = new Ppo( larger, seed ) { Decisions = old.Decisions, Stretch = stretch };
		foreach ( var (before, after) in old.scaling.Pieces.Zip( grown.scaling.Pieces ) )
			Array.Copy( before.Item2, after.Item2, after.Item2.Length );
		static int[] First( int n ) => Enumerable.Range( 0, n ).ToArray();
		static int[] Follow( int a, int first, int b ) => [.. First( a ), .. Enumerable.Range( first, b )];
		var mind = Follow( y, v, memory );
		if ( dynamic ) mind = [.. mind, .. Enumerable.Range( v + width, memory )];
		var gates = Follow( memory, width, memory );
		foreach ( var (from, to, actor) in new[] { (old.policy, grown.policy, true), (old.value, grown.value, false) } )
		{
			var before = from.Pieces( "" );
			var after = to.Pieces( "" );
			for ( int piece = 0; piece < 3; piece++ )
			{
				var a = (float[])before[piece].Item2;
				var b = (float[])after[piece].Item2;
				void Copy( int layer, int target, int[] columns, int[] rows )
				{
					var (w, h) = from.Plan.Layers[layer];
					var (w2, h2) = to.Plan.Layers[target];
					if ( columns.Length != w || rows.Length != h ) throw new ArgumentException( "Expected a complete layer map." );
					int i = from.Plan.Layers.Take( layer ).Sum( l => (l.From + 1) * l.To );
					int j = to.Plan.Layers.Take( target ).Sum( l => (l.From + 1) * l.To );
					for ( int row = 0; row < h; row++ )
					{
						int dest = j + rows[row] * w2;
						Array.Clear( b, dest, w2 );
						for ( int col = 0; col < w; col++ ) b[dest + columns[col]] = a[i + row * w + col];
						b[j + h2 * w2 + rows[row]] = a[i + h * w + row];
					}
				}
				if ( actor )
				{
					Copy( 0, 0, First( source.Sees.Total ), First( x ) );
					Copy( 1, 1, Follow( x, u, memory ), First( y ) );
					Copy( 2, 2, Follow( y, v, memory ), gates );
					if ( dynamic ) Copy( 3, 3, First( y ), First( memory ) );
					if ( logits == null ) Copy( dynamic ? 4 : 3, programmed ? 4 : 3, mind, First( source.Decides.Total ) );
					else
					{
						// A joint categorical energy starts as a sum of independent logits.
						// Preserve moments only for one-to-one copies. New interactions start clean.
						int dst = to.Plan.Layers[^1].From;
						int srcFirst = a.Length - (mind.Length + 1) * source.Decides.Total;
						int dstFirst = b.Length - (dst + 1) * logits.Length;
						Array.Clear( b, dstFirst, b.Length - dstFirst );
						for ( int row = 0; row < logits.Length; row++ )
						{
							if ( piece != 0 && logits[row].Length != 1 ) continue;
							foreach ( int oldRow in logits[row] )
							{
								for ( int col = 0; col < mind.Length; col++ )
									b[dstFirst + row * dst + mind[col]] += a[srcFirst + oldRow * mind.Length + col];
								b[b.Length - logits.Length + row] += a[a.Length - source.Decides.Total + oldRow];
							}
						}
					}
				}
				else
				{
					Copy( 0, 0, mind, First( y ) );
					Copy( 1, 1, First( y ), [0] );
				}
			}
			Array.Copy( before[3].Item2, after[3].Item2, 1 );
			to.Changed();
		}
		grown.Notes["growth parent"] = source.Id;
		return grown;
	}
}
