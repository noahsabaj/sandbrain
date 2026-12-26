using System;
using System.Linq;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

sealed partial class GpuMaths
{
	NeuralNet reference;
	GpuRival observer;
	float[] retention;
	int[] positions;
	int retained;
	Gpu.Memory expected;

	/// <summary>An optional frozen policy on the learner's observations. The cross-entropy
	/// penalty applies to the indicated legal action groups. Each reference has separate memory.
	/// No control, outcome or recurrent state is copied into the learner.</summary>
	internal void Follow( NeuralNet teacher, ReadOnlySpan<float> strength )
	{
		if ( sampling || all is not null || reference is not null )
			throw new InvalidOperationException( "Set one reference before the first practice rollout." );
		int heads = Math.Min( ppo.Guess, groups.Length );
		if ( teacher.Spread is not null || teacher.Rules != kind.Rules ||
			!teacher.Sees.SequenceEqual( kind.Sees.Take( teacher.Sees.Count() ) ) ||
			!teacher.Decides.Take( heads ).SequenceEqual( kind.Decides.Take( heads ) ) ||
			strength.Length != heads )
			throw new ArgumentException( "The reference must see a prefix of the same scaled observations and predict the same actions." );
		var weights = strength.ToArray();
		if ( weights.Any( w => !float.IsFinite( w ) || w < 0f ) ) throw new ArgumentOutOfRangeException( nameof( strength ) );
		if ( !weights.Any( w => w > 0f ) ) return;
		// Only the action prefix participates. Removing a prediction suffix also fixes the
		// padded device stride when the full teacher crosses a tile boundary.
		reference = Temporal.Actions( teacher, heads );
		retention = weights;
		positions = new int[heads];
		for ( int g = 0; g < heads; g++ )
		{
			positions[g] = retained;
			if ( weights[g] > 0f ) retained = checked(retained + groups[g]);
		}
	}

	void Observe( Gpu.List list, ICardWorld world, int step )
	{
		var (players, steps, apart) = played;
		var scores = observer.Think( list, world.Sees, world.Afresh, 0, apart );
		list.Run( gpu.Program( (this, "reference"), 3, Tile, k => Everybody( k, players, ( p, _ ) =>
		{
			var at = (p * (steps + 1) + k.Given( 2 ).As( "u32" )) * retained;
			var from = p * Gpu.Up( reference.Decides.Total );
			for ( int g = 0; g < retention.Length; g++ )
			{
				if ( retention[g] == 0f ) continue;
				var logits = Enumerable.Range( groupStart[g], groups[g] )
					.Select( o => k.Load( "f16", k.Given( 0 ), from + o ).As( "f32" ) ).ToArray();
				var highest = logits.Aggregate( ( a, b ) => a.Max( b ) );
				var mass = logits.Select( v => (v - highest).Exp ).ToArray();
				var total = mass.Aggregate( ( a, b ) => a + b );
				for ( int o = 0; o < mass.Length; o++ )
					k.Store( k.Given( 1 ), at + positions[g] + o, (mass[o] / total).As( "f16" ) );
			}
		} ) ), (Gpu.Up( players ) / Tile, 1, 1), scores, expected.Address, (ulong)step );
	}

	V WithReference( Kernel k, V row, int group, int logit, V chance, V gradient )
	{
		if ( reference is null || group >= retention.Length || retention[group] == 0f ) return gradient;
		var index = row * retained + (positions[group] + logit - groupStart[group]);
		var target = k.Load( "f16", k.Given( 14 ), index ).As( "f32" );
		return gradient + (chance - target) * retention[group];
	}
}
