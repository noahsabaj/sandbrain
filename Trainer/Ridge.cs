using System;

namespace Sandbrain;

/// <summary>Fit a linear readout from successive batches. The examples stay outside the model.
/// The penalty is relative to the mean squared loss. Include a constant input to fit an intercept.</summary>
public sealed class Ridge
{
	readonly int columns, outputs;
	readonly float[] moment, cross;
	long count;
	public Ridge( int columns, int outputs )
	{
		if ( columns < 1 || outputs < 1 ) throw new ArgumentOutOfRangeException();
		this.columns = columns;
		this.outputs = outputs;
		moment = new float[checked(columns * columns)];
		cross = new float[checked(columns * outputs)];
	}

	/// <summary>One feature row and one target row for each example.</summary>
	public void Add( ReadOnlySpan<float> input, ReadOnlySpan<float> target )
	{
		int rows = input.Length / columns;
		if ( rows < 1 || rows * columns != input.Length || (long)rows * outputs != target.Length ) throw new ArgumentException( "Expected complete rows." );
		Accumulate( input, input, rows, columns, columns, moment );
		Accumulate( input, target, rows, columns, outputs, cross );
		count += rows;
	}

	static unsafe void Accumulate( ReadOnlySpan<float> a, ReadOnlySpan<float> b, int rows, int x, int y, float[] result )
	{
		if ( Matrix.HasHardware )
		{
			fixed ( float* input = a, values = b, sums = result )
				Matrix.MultiplyAdd( x, y, rows, input, x, true, values, y, false, sums, y );
			return;
		}
		for ( int n = 0; n < rows; n++ )
			for ( int i = 0; i < x; i++ )
				Rows.Change<AddScaled>( result.AsSpan( i * y, y ), b.Slice( n * y, y ), by: a[n * x + i] );
	}

	/// <summary>Solve the regularized least squares problem by Cholesky factorization and return an ordinary s&amp;brain layer.</summary>
	public NeuralNet Fit( double penalty )
	{
		if ( count == 0 || !double.IsFinite( penalty ) || penalty <= 0 ) throw new ArgumentException( "Supply examples and a positive penalty." );
		int d = columns;
		var lower = new double[moment.Length];
		for ( int i = 0; i < d; i++ )
			for ( int j = 0; j <= i; j++ )
			{
				double a = moment[i * d + j] + (i == j ? count * penalty : 0);
				for ( int k = 0; k < j; k++ ) a -= lower[i * d + k] * lower[j * d + k];
				if ( i == j && !(a > 0 && double.IsFinite( a )) ) throw new ArithmeticException( "Check finite inputs and regularization." );
				lower[i * d + j] = i == j ? Math.Sqrt( a ) : a / lower[j * d + j];
			}
		var weights = new float[checked((d + 1) * outputs)];
		var solution = new double[d];
		for ( int o = 0; o < outputs; o++ )
		{
			for ( int i = 0; i < d; i++ )
			{
				double r = cross[i * outputs + o];
				for ( int j = 0; j < i; j++ ) r -= solution[j] * lower[i * d + j];
				solution[i] = r / lower[i * d + i];
			}
			for ( int i = d - 1; i >= 0; i-- )
			{
				double r = solution[i];
				for ( int j = i + 1; j < d; j++ ) r -= solution[j] * lower[j * d + i];
				weights[o * d + i] = (float)(solution[i] = r / lower[i * d + i]);
				if ( !float.IsFinite( weights[o * d + i] ) ) throw new ArithmeticException( "Invalid fit." );
			}
		}
		return new NeuralNet( [d, outputs], weights );
	}
}
