using System;

namespace Sandbrain;

/// <summary>A nonrecurrent observation encoder with single-query attention over explicit records.</summary>
public static class Attention
{
	/// <summary>The current observation comes first. Each preceding record has the same width
	/// plus one feature for recency. The caller, not a hidden state, owns these observations.</summary>
	public static Plan Read( int inputs, int records, int first, int second, int channels, int outputs, int keys = 16 )
	{
		if ( inputs <= 0 || records <= 0 || first <= 0 || second <= 0 || channels <= 0 || outputs <= 0 || keys <= 0 )
			throw new ArgumentOutOfRangeException();
		var p = new Plan( checked(inputs + (inputs + 1) * records), $"attention over {records} observations, key {keys}, value {channels}" );
		var current = p.Tanh( p.Layer( p.Seen[..inputs], first ) );
		var query = p.Unit( p.Layer( current, keys ) );
		var addresses = new Block[records];
		var content = new Block[records];
		Block? shared = null;
		for ( int i = 0; i < records; i++ )
		{
			var data = p.Seen.Slice( inputs + i * (inputs + 1), inputs + 1 );
			var item = p.Layer( data, keys + channels, shared );
			shared ??= item;
			addresses[i] = item[..keys];
			content[i] = item[keys..];
		}
		var relevance = p.Softmax( p.Multiply( p.Join( addresses ), query, records ) );
		var past = p.Tanh( p.Multiply( relevance, p.Join( content ), 1 ) );
		var features = p.Tanh( p.Layer( [current, past], second ) );
		p.Layer( p.Join( features, past ), outputs );
		return p;
	}
}
