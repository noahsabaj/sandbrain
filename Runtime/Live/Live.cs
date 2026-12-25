using System;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Learns during play from what it's shown: a situation, and what was chosen in it. It goes back over its memories a little every so
/// often, so it can learn from a handful of examples and still change its mind.
/// </summary>
public abstract class LiveLearner
{
	private protected readonly NetTrainer trainer;
	private protected readonly Random random;
	readonly int[] groups, slots = new int[NetTrainer.Together];
	readonly float[] inputs;
	readonly byte[] choices;
	readonly int wide, capacity;

	/// <summary>Everything it's learned so far. It's a new one each time it practises.</summary>
	public NeuralNet Net => trainer.Net;

	/// <summary>Every example it has ever been given, and how many it still remembers.</summary>
	public int Seen { get; private set; }
	public int Count => Math.Min( Seen, capacity );

	public float Rate { get => trainer.Rate; set => trainer.Rate = value; }
	public float HomePull { get => trainer.HomePull; set => trainer.HomePull = value; }

	/// <summary>How much more often newer memories are practised. 0 treats them all alike.</summary>
	public float Recency { get; set; }

	private protected LiveLearner( NeuralNet net, int[] groups, int capacity, int seed )
	{
		(this.groups, this.capacity, wide) = (groups, capacity, net.Plan.Seen.Length);
		(inputs, choices) = (new float[capacity * wide], new byte[capacity * groups.Length]);
		(random, trainer) = (new Random( seed ), new NetTrainer( net ));
	}

	private protected void Keep( ReadOnlySpan<float> situation, ReadOnlySpan<byte> chosen )
	{
		var slot = Seen++ % capacity;
		situation[..wide].CopyTo( inputs.AsSpan( slot * wide ) );
		chosen[..groups.Length].CopyTo( choices.AsSpan( slot * groups.Length ) );
	}

	/// <summary>Go over some memories. Returns how surprising they were on average.</summary>
	public virtual float Practise( int batches = 1, int batchSize = 16 )
	{
		if ( Seen == 0 ) return 0f;
		var surprise = 0f;
		for ( var b = 0; b < batches; b++ )
		{
			for ( int n = 0, some; n < batchSize; n += some )
			{
				some = Math.Min( NetTrainer.Together, batchSize - n );
				for ( var who = 0; who < some; who++ )
				{
					var age = (int)(MathF.Pow( random.NextSingle(), 1f + Recency ) * Count);
					slots[who] = (Seen - 1 - Math.Min( age, Count - 1 )) % capacity;
					inputs.AsSpan( slots[who] * wide, wide ).CopyTo( trainer.Pupils[who].Input );
				}
				Thinker.ThinkTogether( trainer.Pupils.AsSpan( 0, some ) );
				for ( var who = 0; who < some; who++ ) surprise += trainer.Judge( who, groups, choices.AsSpan( slots[who] * groups.Length, groups.Length ) );
				trainer.Blame( some );
			}
			trainer.Step();
		}
		return surprise / (batches * batchSize);
	}
}

/// <summary>
/// Learns which of several things happens next, up to 256 of them. Tell it what it saw and what then happened with
/// <see cref="Remember"/>, call <see cref="LiveLearner.Practise"/>, and ask it what it expects with <see cref="Predict"/>.
/// </summary>
public sealed class LiveClassifier : LiveLearner
{
	/// <param name="net">Best trained beforehand. Its outputs are one score per choice.</param>
	public LiveClassifier( NeuralNet net, int capacity = 512, int seed = 1 ) : base( net, [net.Plan.Out.Length], capacity, seed ) => Recency = 1f;

	public void Remember( float[] input, int answer ) => Keep( input, [checked( (byte)answer )] );

	/// <summary>The chance of each choice, written to <paramref name="chances"/>.</summary>
	public void Predict( float[] input, float[] chances )
	{
		Array.Copy( input, trainer.Pupil.Input, Net.Plan.Seen.Length );
		Scores.ToChances( trainer.Pupil.Think().AsSpan( 0, Net.Plan.Out.Length ), chances.AsSpan( 0, Net.Plan.Out.Length ) );
	}
}

/// <summary>
/// Learns to behave like someone by watching them. Each moment, tell it the situation and what they
/// chose to do. Later, give it a situation and it chooses as they would, including how often they do
/// something unusual. It learns while the game runs, from scratch, in a few minutes of watching.
/// </summary>
public sealed class LiveImitator : LiveLearner
{
	readonly int[] groups;

	/// <summary>Moments watched so far.</summary>
	public int Watched => Seen;

	/// <summary>How surprised it has been lately by what they do. Falls as it gets to know them.</summary>
	public float Surprise { get; private set; } = float.NaN;

	/// <param name="sees">What describes a situation.</param>
	/// <param name="decides">The choices they make at each moment.</param>
	public LiveImitator( Parts sees, Parts decides, int hidden = 32, int capacity = 4096, int seed = 1 )
		: base( new NeuralNet( [sees.Total, hidden, hidden, decides.Total], seed ).Taught( sees, decides ), decides.Lengths, capacity, seed ) => groups = decides.Lengths;

	public void Watch( ReadOnlySpan<float> situation, ReadOnlySpan<byte> chosen ) => Keep( situation, chosen );

	/// <summary>Go back over what it has watched.</summary>
	public override float Practise( int batches = 1, int batchSize = 16 )
	{
		// Settle down as it learns more, so the end result isn't at the mercy of the last few moments
		Rate = 0.004f / (1f + Seen / 1500f);
		if ( Seen == 0 || batches < 1 ) return 0f;
		var surprise = base.Practise( batches, batchSize );
		return Surprise = float.IsNaN( Surprise ) ? surprise : Surprise + (surprise - Surprise) * (1f - MathF.Pow( 0.98f, batches ));
	}

	/// <summary>Choose as they would. Temperature 1 is how varied they are, and lower is more predictable.</summary>
	public void Imitate( ReadOnlySpan<float> situation, Span<byte> chosen, float temperature = 1f )
	{
		situation[..Net.Plan.Seen.Length].CopyTo( trainer.Pupil.Input );
		Scores.Choose( trainer.Pupil.Think(), groups, chosen, temperature, random );
	}
}
