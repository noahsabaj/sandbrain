using System;

namespace Sandbrain;

/// <summary>Recurrent plans with an input-dependent linear map. The serialized plan is the whole controller.</summary>
public static class Plastic
{
	/// <summary>Compile a sigmoid on previously learned features and a rank-one correction into
	/// an independent output layer. The original network, input scaling and recurrent dynamics
	/// stay intact. Neither calibration examples nor a separate evaluator are needed for play.</summary>
	public static NeuralNet Gate( NeuralNet source, ReadOnlySpan<float> normal, float bias, ReadOnlySpan<float> direction )
	{
		var plan = Plan.From( source.Plan.ToString(), source.Plan.Words + ", gated readout" );
		var last = plan.made[^1];
		int width = source.Layers[^1].From, count = source.Decides.Total;
		bool withInput = normal.Length == width + source.Sees.Total;
		if ( last.Op != Op.Layer || last.Number != plan.made.Count - 1 || last.Size != count ||
			(normal.Length != width && !withInput) || direction.Length != count || !float.IsFinite( bias ) )
			throw new ArgumentException( "Supply a complete plane and direction for an independent output." );
		plan.made.RemoveAt( plan.made.Count - 1 );
		var mind = last.From.Length == 1 ? last.From[0] : plan.Join( last.From );
		var pulse = plan.Sigmoid( withInput ? plan.Layer( [plan.Seen, mind], 1 ) : plan.Layer( mind, 1 ) );
		plan.Layer( plan.Join( mind, pulse ), count );
		var before = source.GetParameters();
		int first = before.Length - (width + 1) * count;
		var next = new float[checked(before.Length + normal.Length + 1 + count)];
		Array.Copy( before, next, first );
		normal.CopyTo( next.AsSpan( first ) );
		next[first + normal.Length] = bias;
		for ( int i = 0; i < count; i++ )
		{
			int write = first + normal.Length + 1 + i * (width + 1);
			Array.Copy( before, first + i * width, next, write, width );
			next[write + width] = direction[i];
		}
		Array.Copy( before, before.Length - count, next, next.Length - count, count );
		return new NeuralNet( plan, next ).Taught( source.Sees, source.Decides, source.Rules ).Taking( source.Middle, source.Spread );
	}

	/// <summary>
	/// Each memory value can modulate a learned direction in the current feature-to-output map.
	/// With features h, the instantaneous map is W h + B diag(memory) A h, plus the additive state readout.
	/// The factors A and B are learned. There is no option vocabulary, clock or designated slow group.
	/// </summary>
	public static Plan Programmed( int observations, int first, int second, int memory, int outputs, float lean = 0 )
		=> Programmed( observations, first, second, memory, outputs, lean, recurrent: false );

	/// <summary>When recurrent, any old state coordinate can also modulate a learned
	/// feature before every write gate and proposed update. All coordinates have
	/// the same access. The new matrix columns can start at zero when growing an actor.</summary>
	public static Plan Programmed( int observations, int first, int second, int memory, int outputs, float lean, bool recurrent )
	{
		if ( observations < 1 || first < 1 || second < 1 || memory < 1 || outputs < 1 || !float.IsFinite( lean ) )
			throw new ArgumentOutOfRangeException();
		var plan = new Plan( observations, $"modulated feedback, hidden {first} and {second}, rank {memory}" + (recurrent ? ", modulated writes" : "") );
		var (features, previous) = Temporal.FeedbackInputs( plan, first, second, memory );
		Block axes = recurrent ? plan.Layer( features, memory ) : default;
		Block[] signals = recurrent ? [features, previous, plan.Times( previous, plan.Tanh( axes ) )] : [features, previous];
		var proposals = plan.Layer( signals, memory * 2 );
		var gates = proposals[..memory];
		var next = plan.Blend( previous, plan.Tanh( proposals[memory..] ), plan.Sigmoid( gates ) );
		plan.Remember( previous, next );
		plan.Lean( gates, lean );
		if ( !recurrent ) axes = plan.Layer( features, memory );
		plan.Layer( plan.Join( features, next, plan.Times( next, axes ) ), outputs );
		return plan;
	}
}
