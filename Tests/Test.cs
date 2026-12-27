using System;

/// <summary>What more than one set of checks needs.</summary>
static class Test
{
	/// <summary>A number from -1 to 1.</summary>
	public static float Signed( Random random ) => random.NextSingle() * 2 - 1;

	public static float[] Signed( Random random, int count )
	{
		var numbers = new float[count];
		for ( var i = 0; i < count; i++ ) numbers[i] = Signed( random );
		return numbers;
	}

	/// <summary>The largest difference between two lists of the same length.</summary>
	public static double Apart( ReadOnlySpan<float> a, ReadOnlySpan<float> b )
	{
		if ( a.Length != b.Length || a.Length == 0 ) throw new InvalidOperationException( $"Can't compare {a.Length} numbers with {b.Length}" );
		var most = 0.0;
		for ( var i = 0; i < a.Length; i++ ) most = Math.Max( most, Math.Abs( a[i] - b[i] ) );
		return most;
	}

	/// <summary>How steeply the loss changes with one number, measured by moving it a step each way.</summary>
	public static double Slope( float[] numbers, int i, float step, Func<double> loss )
	{
		var was = numbers[i];
		numbers[i] = was + step;
		var high = loss();
		numbers[i] = was - step;
		var low = loss();
		numbers[i] = was;
		return (high - low) / (2.0 * step);
	}
}
