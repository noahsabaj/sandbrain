using System;

namespace Sandbrain;

/// <summary>
/// Learns from experience during play which of several things happens next. Tell it what it saw and
/// what then happened with <see cref="Remember"/>, call <see cref="Practise"/> a little every so
/// often, and ask it what it expects with <see cref="Predict"/>. It goes back over its memories,
/// recent ones more often, so it can learn from a handful of examples and still change its mind.
/// </summary>
public sealed class LiveClassifier
{
	readonly NetTrainer trainer;
	readonly float[] inputs;
	readonly int[] answers;
	readonly int inputCount, choices, capacity;
	readonly Random random;
	int written;

	public NeuralNet Net { get; }

	/// <summary>Examples it still remembers.</summary>
	public int Count => Math.Min( written, capacity );

	/// <summary>Every example it has ever been given.</summary>
	public int Seen => written;

	public float Rate { get => trainer.Rate; set => trainer.Rate = value; }
	public float HomePull { get => trainer.HomePull; set => trainer.HomePull = value; }

	/// <summary>How much more often newer memories are practised. 0 treats them all alike.</summary>
	public float Recency { get; set; } = 1f;

	/// <param name="net">Best trained beforehand. Its outputs are one score per choice.</param>
	public LiveClassifier( NeuralNet net, int capacity = 512, int seed = 1 )
	{
		Net = net;
		this.capacity = capacity;
		inputCount = net.Sizes[0];
		choices = net.Sizes[^1];
		inputs = new float[capacity * inputCount];
		answers = new int[capacity];
		random = new Random( seed );
		trainer = new NetTrainer( net );
	}

	/// <summary>The chance of each choice, written to <paramref name="chances"/>.</summary>
	public void Predict( float[] input, float[] chances )
	{
		Array.Copy( input, Net.Input, inputCount );
		Scores.ToChances( Net.Think().AsSpan( 0, choices ), chances.AsSpan( 0, choices ) );
	}

	public void Remember( float[] input, int answer )
	{
		var slot = written % capacity;
		Array.Copy( input, 0, inputs, slot * inputCount, inputCount );
		answers[slot] = answer;
		written++;
	}

	/// <summary>Go over some memories. Returns how surprising they were on average.</summary>
	public float Practise( int batches = 1, int batchSize = 16 )
	{
		if ( written == 0 )
			return 0f;

		var surprise = 0f;
		for ( var b = 0; b < batches; b++ )
		{
			for ( var n = 0; n < batchSize; n++ )
			{
				var age = (int)(MathF.Pow( random.NextSingle(), 1f + Recency ) * Count);
				var slot = (written - 1 - Math.Min( age, Count - 1 )) % capacity;
				Array.Copy( inputs, slot * inputCount, Net.Input, 0, inputCount );
				Net.Think();
				surprise += trainer.LearnChoice( 0, choices, answers[slot] );
			}
			trainer.Step();
		}

		return surprise / (batches * batchSize);
	}
}
