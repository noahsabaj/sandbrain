using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>A trained network, kept as code so that it's always part of the game. The trainer writes these.</summary>
public abstract class SavedBrain
{
	public abstract string Name { get; }
	public abstract int[] Sizes { get; }
	public abstract float Scale { get; }
	public abstract string Data { get; }

	/// <summary>How many numbers each player remembers from one decision to the next.</summary>
	public virtual int Memory => 0;

	/// <summary>The network that predicts what they'll sense next, if they look ahead. It's used just as <see cref="Foresight"/> says.</summary>
	public virtual int[] AheadSizes => null;
	public virtual float AheadScale => 1f;
	public virtual string AheadData => "";

	/// <summary>The usual middle and spread of each number players see.</summary>
	public abstract float[] Middle { get; }
	public abstract float[] Spread { get; }
}

/// <summary>The trained networks in this game.</summary>
public static class Brains
{
	static readonly Dictionary<string, NeuralNet> loaded = new();
	static readonly Dictionary<string, Foresight> loadedAhead = new();

	// Networks that weren't there last time, and when that was. One can turn up while the game's running, straight after practice
	static readonly Dictionary<string, RealTimeSince> missing = new();

	static SavedBrain Saved( string name )
	{
		if ( missing.TryGetValue( name, out var since ) && since < 2f )
			return null;
		var saved = Look( name );
		if ( saved is null ) missing[name] = 0f;
		return saved;
	}

	static SavedBrain Look( string name ) => TypeLibrary.GetTypes<SavedBrain>().Where( t => !t.IsAbstract ).Select( t => t.Create<SavedBrain>() ).FirstOrDefault( b => b.Name == name );

	/// <summary>The network for this kind of player, or null if it hasn't been trained. Everyone of the kind shares it.</summary>
	public static NeuralNet Find( string name )
	{
		if ( loaded.TryGetValue( name, out var net ) )
			return net;

		var saved = Saved( name );
		return saved is null ? null : loaded[name] = NeuralNet.Load( saved.Sizes, saved.Scale, saved.Data, saved.Memory ).TakeUnscaled( saved.Middle, saved.Spread );
	}

	/// <summary>How this kind of player looks ahead, or null if they never learned to.</summary>
	public static Foresight FindAhead( string name )
	{
		if ( loadedAhead.TryGetValue( name, out var ahead ) )
			return ahead;
		var saved = Saved( name );
		return saved?.AheadSizes is null ? null : loadedAhead[name] = new Foresight( NeuralNet.Load( saved.AheadSizes, saved.AheadScale, saved.AheadData ), saved.Sizes[0], saved.Sizes[^1], saved.Spread );
	}
}
