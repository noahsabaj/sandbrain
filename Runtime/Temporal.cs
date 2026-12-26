using System;
using System.Linq;

namespace Sandbrain;

/// <summary>Recurrent policies with learned rates, optional external clocks or learned conditioning.</summary>
public static class Temporal
{
	/// <summary>A single recurrent bank. Any channel can change how the next observation is encoded.
	/// All gates are evaluated on every step, with no assigned frequency or manager.</summary>
	public static Plan Feedback( int observations, int first, int second, int memory, int outputs )
	{
		if ( observations < 1 || first < 1 || second < 1 || memory < 1 || outputs < 1 ) throw new ArgumentOutOfRangeException();
		var plan = new Plan( observations, $"recurrent feedback, hidden {first} and {second}, memory {memory}" );
		var x = plan.Tanh( plan.Layer( plan.Seen, first ) );
		var previous = plan.Recall( memory );
		var features = plan.Tanh( plan.Layer( [x, previous], second ) );
		var now = plan.Rethink( features, previous, previous );
		plan.Layer( plan.Join( features, now ), outputs );
		return plan;
	}

	/// <summary>Shared encoder and fast memory. The slower state is replaced only on a pulse in the last input. No new file-format operations.</summary>
	public static Plan Clocked( int observations, int[] hidden, int fast, int slow, int outputs, bool feedback = false )
		=> Coupled( observations, hidden, fast, slow, outputs, feedback, true, false );

	/// <summary>A second memory learns its own update timing. The current state influences the first
	/// memory and is in turn updated from it. A joint gate can update the entire state as a unit.</summary>
	public static Plan Adaptive( int observations, int[] hidden, int memory, int context, int outputs, bool joint = false )
		=> Coupled( observations, hidden, memory, context, outputs, true, false, joint );

	static Plan Coupled( int observations, int[] hidden, int fast, int slow, int outputs, bool feedback, bool timed, bool joint )
	{
		if ( observations < 1 || fast < 1 || slow < 1 || hidden is not { Length: > 0 } ) throw new ArgumentOutOfRangeException();
		var plan = timed
			? new Plan( observations + 1, $"two clocks, fast {fast}, slow {slow}" + (feedback ? ", with feedback" : "") )
			: new Plan( observations, $"coupled memories {fast} and {slow}, with " + (joint ? "one learned gate" : "independent gates") );
		var features = plan.Hidden( plan.Seen[..observations], hidden );
		var previous = plan.Recall( fast );
		var kept = plan.Recall( slow );
		var now = plan.Rethink( features, previous, previous, feedback ? kept : default );
		var rates = feedback ? (joint ? 1 : slow) : 0;
		var change = plan.Layer( [features, now, kept], slow + rates );
		var gate = timed ? plan.Seen.Slice( observations, 1 ) : default;
		if ( feedback )
		{
			// Neither variant needs a prescribed rate. The clocked control has an additional hard mask.
			var rate = change[slow..];
			plan.Lean( rate, by: 0f );
			var learned = plan.Sigmoid( rate );
			gate = timed ? plan.Times( learned, gate ) : learned;
		}
		var goal = plan.Blend( kept, plan.Tanh( change[..slow] ), gate );
		plan.Remember( kept, goal );
		plan.Layer( plan.Join( features, now, goal ), outputs );
		return plan;
	}

	/// <summary>Expose a learned conditioning vector both to the encoder and directly to the final logits.
	/// The conditioning occupies the last inputs and can be initialized from observed behavior.</summary>
	public static Plan Conditioned( int inputs, int[] hidden, int memory, int channels, int outputs )
	{
		if ( channels < 1 || channels >= inputs || memory < 1 || hidden is not { Length: > 0 } ) throw new ArgumentOutOfRangeException();
		var plan = new Plan( inputs, $"memory {memory}, conditioned on {channels} channels" );
		var features = plan.Hidden( plan.Seen, hidden );
		var previous = plan.Recall( memory );
		var now = plan.Rethink( features, previous, previous );
		plan.Layer( plan.Join( features, now, plan.Seen.Slice( inputs - channels, channels ) ), outputs );
		return plan;
	}

	/// <summary>Keep only the leading action scores of a standard recurrent policy. Used for frozen inference when the rest are training auxiliaries.</summary>
	public static NeuralNet Actions( NeuralNet source, int groups )
	{
		var parts = source.Decides.Take( groups ).ToArray();
		if ( parts.Length != groups || groups < 1 ) throw new ArgumentOutOfRangeException( nameof( groups ) );
		if ( groups == source.Decides.Count() ) return source;
		var plan = Plan.From( source.Plan.ToString(), source.Plan.Words );
		var last = plan.made[^1];
		if ( last.Op != Op.Layer || last.Number != plan.made.Count - 1 ) throw new ArgumentException( "Expected an independent final layer." );
		int outputs = parts.Sum( p => p.Length );
		plan.made[^1] = last with { Size = outputs };
		var keep = source.GetParameters();
		int drop = (last.Size - outputs) * (source.Layers[^1].From + 1);
		Array.Copy( keep, keep.Length - last.Size, keep, keep.Length - drop - outputs, outputs );
		return new NeuralNet( plan, keep[..^drop] ).Taught( source.Sees, [.. parts], source.Rules ).Taking( source.Middle, source.Spread );
	}
}
