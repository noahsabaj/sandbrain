using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Predicting what comes next. From what a player makes of what they see, what they remember, and what they've just
/// decided to do, a second network predicts everything they'll sense a moment later, and guesses at things they can't
/// sense at all. Its mistakes teach the player's own network what's worth noticing and what's worth remembering.
/// </summary>
public sealed partial class Ppo
{
	readonly Network foresight;
	float[] usualTruth = [];

	/// <summary>How many things players try to work out that they can't see.</summary>
	public int Wonders { get; }

	/// <summary>How much their memory is shaped by predicting what they'll sense next, and by working out what they can't.</summary>
	public float ForesightWeight { get; set; } = 1f;
	public float WonderWeight { get; set; } = 1f;

	/// <summary>How much of what changes from one moment to the next they see coming. 0 is no better than expecting nothing to change.</summary>
	public double Foresees { get; private set; }

	/// <summary>How much they've worked out of what they can't see. 0 is no better than always guessing what's usual, and 1 is knowing.</summary>
	public double Guesses { get; private set; }
	public int[] ForesightSizes { get; } = [];

	/// <summary>
	/// The network that predicts, ready for the game: from what the player's last layer worked from and one number for each
	/// option, 1 if it was chosen, to what will be sensed, just as it is, and then the guesses.
	/// </summary>
	public NeuralNet ForesightForGame()
	{
		var weights = foresight.Parameters.ToArray();
		var (middle, spread) = InputScale;
		int from = ForesightSizes[1], to = ForesightSizes[2], start = (ForesightSizes[0] + 1) * from;
		for ( var o = 0; o < inputs; o++ )
		{
			for ( var i = 0; i < from; i++ ) weights[start + o * from + i] *= spread[o];
			weights[start + to * from + o] = weights[start + to * from + o] * spread[o] + middle[o];
		}
		return new NeuralNet( ForesightSizes, weights );
	}

	void FindUsual( IReadOnlyList<Fragment> fragments )
	{
		var usual = new float[Wonders];
		var count = 0;
		foreach ( var f in fragments )
			for ( var i = 0; i < f.Wondered.Length; i++ ) { usual[i % Wonders] += f.Wondered[i]; if ( i % Wonders == 0 ) count++; }
		usualTruth = usual.Select( x => x / Math.Max( 1, count ) ).ToArray();
	}

	void LookAhead( Worker k, Experience all, List<Piece> stretches, int first, ReadOnlySpan<int> block, float scale )
	{
		var (tape, mind, answers) = (k.Foresight, PolicySizes[^2] + Memory, inputs + Wonders);
		var wide = mind + actions;
		for ( var n = 0; n < TogetherSize; n++ )
		{
			Array.Copy( k.Policy.After, n * mind, tape.Input, n * wide, mind );
			var did = tape.Input.AsSpan( n * wide + mind, actions );
			did.Clear();
			if ( block[n] < 0 ) continue;
			for ( var g = 0; g < groups.Length; g++ ) did[groupStart[g] + all.Choices[block[n] * groups.Length + g]] = 1f;
		}
		foresight.Forward( tape, TogetherSize );

		var (eachSense, eachWonder) = (scale * ForesightWeight / inputs, scale * WonderWeight);
		for ( var n = 0; n < TogetherSize; n++ )
		{
			var error = tape.OutputError.AsSpan( n * answers, answers );
			var i = block[n];
			if ( i < 0 ) { error.Clear(); continue; }
			var said = tape.Output.AsSpan( n * answers, answers );
			var piece = stretches[first + n % Abreast];
			var within = piece.Within + n / Abreast;

			// A new round has nothing to do with how the last one ended
			if ( all.Ended[i] ) error[..inputs].Clear();
			else
			{
				var now = all.Seen.AsSpan( i * inputs, inputs );
				var next = within + 1 < piece.Of.Steps ? all.Seen.AsSpan( (i + 1) * inputs, inputs ) : piece.After;
				double missed = 0, changed = 0;
				for ( var x = 0; x < inputs; x++ )
				{
					var off = said[x] - next[x];
					missed += off * off;
					changed += (next[x] - now[x]) * (next[x] - now[x]);
					error[x] = Math.Clamp( off, -3f, 3f ) * eachSense;
				}
				k.Missed += missed;
				k.Changed += changed;
			}
			for ( var w = 0; w < Wonders; w++ )
			{
				var truth = piece.Of.Wondered[within * Wonders + w];
				var off = said[inputs + w] - truth;
				k.WonderMissed += off * off;
				k.WonderSpread += (truth - usualTruth[w]) * (truth - usualTruth[w]);
				error[inputs + w] = off * eachWonder;
			}
		}
		foresight.Backward( tape, TogetherSize, toInputs: true );
		for ( var n = 0; n < TogetherSize; n++ )
			Array.Copy( tape.Errors[0], n * wide, k.Policy.AlsoWrong, n * mind, mind );
	}
}
