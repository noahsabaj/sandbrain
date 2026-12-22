using System;

namespace Sandbrain;

/// <summary>
/// Learns to behave like someone by watching them. Each moment, tell it the situation and what they
/// chose to do. Later, give it a situation and it chooses as they would, including how often they do
/// something unusual. It learns while the game runs, from scratch, in a few minutes of watching.
/// </summary>
public sealed class LiveImitator
{
	readonly NetTrainer trainer;
	readonly int[] groups;
	readonly float[] inputs;
	readonly byte[] choices;
	readonly int inputCount, capacity;
	readonly Random random;
	int written;

	public NeuralNet Net { get; }

	/// <summary>Moments watched so far.</summary>
	public int Watched => written;

	/// <summary>How surprised it has been lately by what they do. Falls as it gets to know them.</summary>
	public float Surprise { get; private set; } = float.NaN;

	/// <param name="inputCount">How many numbers describe a situation.</param>
	/// <param name="groups">How many options there are for each choice made at the same moment.</param>
	public LiveImitator( int inputCount, int[] groups, int hidden = 32, int capacity = 4096, int seed = 1 )
	{
		this.inputCount = inputCount;
		this.groups = groups;
		this.capacity = capacity;
		var total = 0;
		foreach ( var g in groups )
			total += g;
		Net = new NeuralNet( [inputCount, hidden, hidden, total], seed );
		trainer = new NetTrainer( Net ) { Rate = 0.004f };
		inputs = new float[capacity * inputCount];
		choices = new byte[capacity * groups.Length];
		random = new Random( seed );
	}

	public void Watch( ReadOnlySpan<float> situation, ReadOnlySpan<byte> chosen )
	{
		var slot = written++ % capacity;
		situation[..inputCount].CopyTo( inputs.AsSpan( slot * inputCount ) );
		chosen[..groups.Length].CopyTo( choices.AsSpan( slot * groups.Length ) );
	}

	/// <summary>Go back over what it has watched.</summary>
	public void Practise( int batches = 1, int batchSize = 16 )
	{
		var count = Math.Min( written, capacity );
		if ( count == 0 )
			return;

		// Settle down as it learns more, so the end result isn't at the mercy of the last few moments
		trainer.Rate = 0.004f / (1f + written / 1500f);
		for ( var b = 0; b < batches; b++ )
		{
			var surprise = 0f;
			for ( var n = 0; n < batchSize; n++ )
			{
				var slot = random.Next( count );
				Array.Copy( inputs, slot * inputCount, Net.Input, 0, inputCount );
				Net.Think();
				surprise += trainer.LearnChoices( groups, choices.AsSpan( slot * groups.Length, groups.Length ) );
			}
			trainer.Step();
			surprise /= batchSize;
			Surprise = float.IsNaN( Surprise ) ? surprise : Surprise + (surprise - Surprise) * 0.02f;
		}
	}

	/// <summary>Choose as they would. Temperature 1 is how varied they are, and lower is more predictable.</summary>
	public void Imitate( ReadOnlySpan<float> situation, Span<byte> chosen, float temperature = 1f )
	{
		situation[..inputCount].CopyTo( Net.Input );
		var scores = Net.Think();
		var start = 0;
		for ( var g = 0; g < groups.Length; g++ )
		{
			chosen[g] = (byte)Scores.Choose( scores, start, groups[g], temperature, random.NextSingle() );
			start += groups[g];
		}
	}
}
