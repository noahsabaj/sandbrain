using System;

namespace Sandbrain;

/// <summary>Device-resident batches with a custom loss. Write Input, call Predict, write the per-example
/// derivatives into Gradient, then Update. Inputs, outputs and derivatives have padded row strides.</summary>
sealed class CardBatch
{
	public readonly GpuNetwork Network;
	public readonly int Count;
	public ulong Input => Network.Row( Network.Seen );
	public ulong Output => Network.Row( Network.Out );
	public ulong Gradient => Network.Wrong( Network.Out );
	public const string Type = "f16";

	public CardBatch( Gpu gpu, Network network, int rows, int room = 0 )
	{
		if ( network.Plan.Remembers != 0 || rows < 1 ) throw new ArgumentException( "Use a positive stateless batch." );
		int unit = GpuNetwork.Least;
		Count = checked((rows + unit - 1) / unit * unit);
		Network = new( gpu, Type, network, Math.Max( Gpu.Up( room ), Count ) );
	}

	public void Predict( Gpu.List list ) => Network.Forward( list, Count, 1 );

	/// <summary>Rows past the last sample, and any other padding, need zero gradient. Specify the effective batch size.</summary>
	public void Update( Gpu.List list, float rate, int count )
	{
		if ( !(rate > 0 && float.IsFinite( rate )) || count < 1 || count > Count ) throw new ArgumentOutOfRangeException();
		foreach ( var back in Network.Backward( list, Count, 1 ) )
		{
			list.Wait();
			back();
		}
		Network.Step( list.Wait(), 1f / count, rate );
	}
}
