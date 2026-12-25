using System;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// A fast copy of a game for players to learn in, with a fixed number of places for them. It's best for one to be a single round: build it
/// ready to start, and when it's over, another is built. Each is only ever used by one thread at a time.
/// </summary>
public interface IWorld
{
	/// <summary>How many players there's room for, up to 128.</summary>
	int Places => 1;

	/// <summary>
	/// Move on to the next decision. Do what everybody chose, and then for each of them say how it went and show them what they see now. The
	/// first time, nobody has chosen anything yet, so there's only showing to do. The world's over when everybody's round is, and
	/// nobody is shown anything more.
	/// </summary>
	void Step( ReadOnlySpan<Place> places );
}

/// <summary>A player's place in a world. It's where the world finds out what they chose, and says what came of it.</summary>
public sealed class Place
{
	readonly Kind kind;
	readonly byte[] choices;
	bool hasChosen;
	int shown;

	internal readonly float[] View, Remembered;

	/// <summary>Whether they've something to decide, whether they decided something last time, and whether they've done anything since their last round ended.</summary>
	internal bool IsPlaying => shown > 0;
	internal bool Decided, InRound;

	internal Place( Kind kind ) => (this.kind, choices, View, Remembered) = (kind, new byte[kind.Decides.Lengths.Length], new float[kind.Sees.Total], new float[kind.Remembers]);

	/// <summary>What they chose, one option from each group. Empty if they'd nothing to decide, because they weren't shown anything last time or the world has only just begun.</summary>
	public ReadOnlySpan<byte> Chose => hasChosen ? choices : default;

	/// <summary>How good or bad things have been for them since the last decision. If they're sitting out, it counts towards the last thing they did.</summary>
	public float Reward;

	/// <summary>Whether their round is over, so that nothing after this is their doing. If they're shown anything now, it's the start of their next one.</summary>
	public bool Ended;

	/// <summary>Show them what they see now, all at once or a few numbers at a time. Anybody who isn't shown anything sits out until they are.</summary>
	public void See( params ReadOnlySpan<float> numbers )
	{
		if ( shown + numbers.Length > View.Length ) throw new InvalidOperationException( $"They see {View.Length} numbers ({kind.Sees}), and this world gives them more" );
		numbers.CopyTo( View.AsSpan( shown ) );
		shown += numbers.Length;
	}

	internal void Choose( ReadOnlySpan<byte> chosen )
	{
		chosen.CopyTo( choices );
		hasChosen = Decided = InRound = true;
	}

	/// <summary>Have the world take its step, and make sure that nobody's been shown half of what they should see.</summary>
	internal static void Step( IWorld world, Place[] places )
	{
		foreach ( var p in places ) (p.Reward, p.Ended, p.shown) = (0f, false, 0);
		world.Step( places );
		foreach ( var p in places )
		{
			p.hasChosen = false;
			if ( p.shown > 0 && p.shown < p.View.Length ) throw new InvalidOperationException( $"They see {p.View.Length} numbers ({p.kind.Sees}), and this world only shows them {p.shown}" );
		}
	}

	/// <summary>Whether everybody's round is over, and there's nothing more for anybody to do.</summary>
	internal static bool AreDone( Place[] places )
	{
		var ended = false;
		foreach ( var p in places )
		{
			if ( p.shown > 0 || (p.InRound && !p.Ended) ) return false;
			ended |= p.Ended;
		}
		return ended;
	}
}

/// <summary>One world after another, with the same places.</summary>
sealed class Table
{
	public readonly Place[] Places;
	readonly Func<int, IWorld> build;
	readonly int every;
	IWorld world;

	/// <summary>What its latest world was built with.</summary>
	public int Number { get; private set; }

	/// <param name="every">How many of these there are. They take turns at the numbers, so that no two worlds are ever built with the same one.</param>
	public Table( Kind kind, Func<int, IWorld> build, int number, int every )
	{
		(this.build, Number, this.every, world) = (build, number, every, build( number ));
		Places = Enumerable.Range( 0, world.Places ).Select( _ => new Place( kind ) ).ToArray();
		Place.Step( world, Places );
	}

	public void Step()
	{
		Place.Step( world, Places );
		if ( !Place.AreDone( Places ) ) return;

		// How the last one went is still to be read
		var went = Places.Select( p => (p.Reward, p.Ended) ).ToArray();
		world = build( Number += every );
		Place.Step( world, Places );
		for ( var n = 0; n < went.Length; n++ ) (Places[n].Reward, Places[n].Ended) = went[n];
	}
}

public static class Worlds
{
	/// <summary>Play a world with a trained network, as the game would, until everybody's round is over.</summary>
	/// <param name="temperature">At 0 they always do what looks best. 1 is how they are in practice.</param>
	/// <param name="watch">Told each time somebody decides something: which place they're in, and what they chose.</param>
	/// <returns>What each of them got for it.</returns>
	public static float[] Play( this IWorld world, NeuralNet net, Random random, float temperature = 1f, Action<int, byte[]> watch = null )
	{
		var kind = new Kind { Sees = net.Sees, Decides = net.Decides };
		var places = Enumerable.Range( 0, world.Places ).Select( _ => new Place( kind ) ).ToArray();
		var (minds, got, over, chosen) = (places.Select( _ => new Thinker( net ) ).ToArray(), new float[places.Length], new bool[places.Length], new byte[net.Decides.Lengths.Length]);
		while ( true )
		{
			Place.Step( world, places );
			for ( var n = 0; n < places.Length; n++ )
			{
				if ( !over[n] ) got[n] += places[n].Reward;
				if ( !places[n].Ended ) continue;
				(over[n], places[n].InRound, minds[n]) = (true, false, new Thinker( net ));
			}
			if ( over.All( o => o ) || Place.AreDone( places ) ) return got;

			for ( var n = 0; n < places.Length; n++ ) places[n].View.CopyTo( minds[n].Input, 0 );
			Thinker.ThinkTogether( minds.Where( ( _, n ) => places[n].IsPlaying ).ToArray() );
			for ( var n = 0; n < places.Length; n++ )
			{
				if ( !places[n].IsPlaying ) continue;
				Scores.Choose( minds[n].Output, net.Decides.Lengths, chosen, temperature, random );
				places[n].Choose( chosen );
				watch?.Invoke( n, chosen );
			}
		}
	}
}
