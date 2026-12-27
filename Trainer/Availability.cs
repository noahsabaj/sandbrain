using System;
using V = Sandbrain.Kernel.V;

namespace Sandbrain;

sealed partial class GpuMaths
{
	float[] importance, pressure;

	/// <summary>
	/// Optional credit reweighting for rarely available controls. Call once after an
	/// ordinary calibration rollout, before learning. The frequency is the fraction of
	/// decisions in which the control was enabled. It never depends on which action
	/// the policy chose. The loss can include KL(uniform || policy) on those controls.
	/// Game-time probabilities, recorded log likelihoods, critic and auxiliary targets
	/// are unchanged. The same factors apply for the rest of this trainer's lifetime.
	/// </summary>
	internal (float Fraction, float Scale)[] BalanceAvailability( float maximum, float uniform )
	{
		if ( !float.IsFinite( maximum ) || maximum < 1 || !float.IsFinite( uniform ) || uniform < 0 )
			throw new ArgumentOutOfRangeException( nameof( maximum ), "Use finite limits, a scale of at least one and nonnegative pressure." );
		var (players, steps, _) = played;
		if ( sampling || players < 1 || steps < 1 || importance != null )
			throw new InvalidOperationException( "Calibrate once after collecting a training rollout." );
		gpu.Wait();
		var table = Borrow<byte>( choices );
		int heads = Math.Min( groups.Length, ppo.Guess );
		var result = new (float Fraction, float Scale)[heads];
		importance = new float[heads]; pressure = new float[heads];
		for ( int g = 0; g < heads; g++ )
		{
			int active = 0;
			for ( int p = 0; p < players; p++ )
			{
				int from = p * (steps + 1) * groups.Length + g;
				for ( int t = 0; t < steps; t++ )
					if ( table[from + t * groups.Length] < groups[g] ) active++;
			}
			float fraction = active / (float)(players * steps);
			importance[g] = Math.Min( maximum, 1 / MathF.Sqrt( Math.Max( fraction, 1f / (players * steps) ) ) );
			pressure[g] = uniform * (1 - fraction);
			result[g] = (fraction, importance[g]);
		}
		return result;
	}

	V AdjustAvailability( int group, V probability, V gradient )
	{
		if ( importance == null || group >= importance.Length || groups[group] == 1 ) return gradient;
		if ( pressure[group] != 0 ) gradient += (probability + (-1.0 / groups[group])) * pressure[group];
		return importance[group] == 1 ? gradient : gradient * importance[group];
	}
}
