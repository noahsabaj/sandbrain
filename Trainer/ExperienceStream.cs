using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>One intact on-policy match. Each row holds the player's own observation, recurrent features
/// before the output layer, and one executed choice per group. No simulator internals or rival ID.</summary>
public sealed record ExperienceStream( int Steps, float[] Public, float[] Features, byte[] Choices, int Result )
{
    public void Check( int inputs, int features, int[] sizes )
    {
        if ( Steps < 2 || Result is < -1 or > 1 || inputs < 1 || features < 1 || sizes.Length == 0 ||
            Public.Length != (long)Steps * inputs || Features.Length != (long)Steps * features ||
            Choices.Length != (long)Steps * sizes.Length || !Public.All( float.IsFinite ) || !Features.All( float.IsFinite ) )
            throw new ArgumentException( "Expected complete finite trajectories." );
        for ( int i = 0; i < Choices.Length; i++ )
            if ( Choices[i] >= sizes[i % sizes.Length] ) throw new ArgumentException( "Out of bounds action." );
    }
}
