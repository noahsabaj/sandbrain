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
	/// A two-hidden-layer feedforward actor can gain memory with freshValue set. Its
	/// old critic read raw observations and the new critic reads latent features, so it
	/// is reinitialized. Warm that critic before taking further actor steps.
	/// Optional encoder supplies only the two hidden layers of a compatible feedforward
	/// network. The extra units start with no effect on the policy or the value function.
	/// </summary>
	public static Ppo GrowFeedback( byte[] kept, Kind larger, int seed, int stretch = 64, int[][] logits = null,
		bool freshValue = false, NeuralNet encoder = null )
	{
		var source = NeuralNet.Load( kept );
		if ( source.Rules != larger.Rules || Parts.Difference( source.Sees, larger.Sees ) != null ||
			(logits == null && !source.Decides.SequenceEqual( larger.Decides.Take( source.Decides.Count() ) )) )
			throw new ArgumentException( "Keep the same rules, inputs and leading controls." );
		if ( logits != null && (logits.Length != larger.Decides.Total || logits.Any( r => r == null ||
			r.Any( i => (uint)i >= source.Decides.Total ) || r.Distinct().Count() != r.Length )) )
			throw new ArgumentException( "Supply a set of original logit indices for every new score." );
		static (int First, int Second, int Memory, bool Dynamic, bool Recurrent) Read( Plan p )
		{
			var l = p.Layers;
			if ( p.Remembers == 0 ? l.Length != 3 : l.Length is not (4 or 5) )
				throw new ArgumentException( "Expected two hidden layers and at most one feedback bank." );
			int x = p.Seen.Length, a = l[0].To, b = l[1].To, m = p.Remembers, y = p.Out.Length;
			bool recurrent = l.Length == 5 && l[2].To == m;
			var expected = m == 0 ? Plan.Usual( [x, a, b, y] ) :
				l.Length == 4 ? Temporal.Feedback( x, a, b, m, y ) : Plastic.Programmed( x, a, b, m, y, 0, recurrent );
			// Initialization offsets never participate in inference.
			static string Body( Plan graph ) => string.Join( ";", graph.ToString().Split( "; " ).Where( t => !t.StartsWith( "Lean ", StringComparison.Ordinal ) ) );
			if ( Body( expected ) != Body( p ) ) throw new ArgumentException( "Unexpected feedback topology." );
			return (a, b, m, l.Length == 5, recurrent);
		}
		var (x, y, memory, dynamic, writes) = Read( source.Plan );
		var (u, v, width, programmed, writable) = Read( larger.Plan );
		if ( width == 0 || memory == 0 && !freshValue )
			throw new ArgumentException( "Adding feedback requires a recurrent destination and a fresh latent-input critic." );
		if ( x > u || y > v || memory > width || dynamic && !programmed || writes && !writable || larger.Hidden is not { Length: 2 }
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
		int change = writable ? 3 : 2;
		var update = writes ? mind : Follow( y, v, memory );
		foreach ( var (from, to, actor) in new[] { (old.policy, grown.policy, true), (old.value, grown.value, false) } )
		{
			if ( !actor && freshValue ) continue;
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
					if ( memory > 0 ) Copy( writes ? 3 : 2, change, update, gates );
					else if ( piece == 0 )
					{
						// Every new channel initially writes at the same rate. The
						// candidate paths remain random and the readout ignores them.
						int first = to.Plan.Layers.Take( change ).Sum( l => (l.From + 1) * l.To );
						int columns = to.Plan.Layers[change].From;
						Array.Clear( b, first, width * columns );
						Array.Clear( b, first + 2 * width * columns, width );
					}
					if ( dynamic ) Copy( writes ? 2 : 3, writable ? 2 : 3, First( y ), First( memory ) );
					if ( logits == null ) Copy( from.Plan.Layers.Length - 1, to.Plan.Layers.Length - 1, mind, First( source.Decides.Total ) );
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
		if ( freshValue ) grown.Notes["fresh value"] = "true";
		if ( encoder != null )
		{
			var (units, features, recurrence, _, _) = Read( encoder.Plan );
			if ( recurrence != 0 || units != u - x || features != v - y || encoder.Rules != source.Rules ||
				!encoder.Sees.SequenceEqual( source.Sees ) || !source.Middle.AsSpan().SequenceEqual( encoder.Middle ) ||
				!source.Spread.AsSpan().SequenceEqual( encoder.Spread ) )
				throw new ArgumentException( "Match the new widths, observation scaling and rules with a feedforward encoder." );
			// Copy a new diagonal block. The new features consume no old units and
			// no memory. Every connection is trainable, including the initial zeros.
			int input = source.Sees.Total;
			var values = encoder.GetParameters();
			var parameters = grown.policy.Parameters;
			Array.Copy( values, 0, parameters, x * input, units * input );
			Array.Copy( values, units * input, parameters, u * input + x, units );
			int fromAt = (input + 1) * units, toAt = (input + 1) * u, step = u + width;
			for ( int i = 0; i < features; i++ )
			{
				int at = toAt + (i + y) * step;
				Array.Clear( parameters, at, step );
				Array.Copy( values, fromAt + i * units, parameters, at + x, units );
			}
			Array.Copy( values, fromAt + features * units, parameters, toAt + v * step + y, features );
			grown.policy.Changed();
			grown.Notes["input features"] = encoder.Id;
		}
		return grown;
	}
}
