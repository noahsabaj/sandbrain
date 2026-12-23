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
	public virtual int Notes => 0;

	/// <summary>The network that predicts what they'll sense next, if they look ahead. It's used just as <see cref="Foresight"/> says.</summary>
	public virtual int[] AheadSizes => null;
	public virtual float AheadScale => 1f;
	public virtual string AheadData => "";

	/// <summary>Whether what it predicts still has to be put back to its usual size with <see cref="Middle"/> and <see cref="Spread"/>.</summary>
	public virtual bool AheadIsScaled => false;

	/// <summary>The usual middle and spread of each number players see.</summary>
	public abstract float[] Middle { get; }
	public abstract float[] Spread { get; }
}

/// <summary>The trained networks in this game.</summary>
public static class Brains
{
	/// <summary>A network that's in use, and what it was made from.</summary>
	sealed class Loaded { public NeuralNet Net; public Foresight Ahead; public string Data; public RealTimeSince Checked; }
	static readonly Dictionary<string, Loaded> loaded = new();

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
	public static NeuralNet Find( string name ) => Get( name )?.Net;

	/// <summary>How this kind of player looks ahead, or null if they never learned to.</summary>
	public static Foresight FindAhead( string name ) => Get( name )?.Ahead;

	static Loaded Get( string name )
	{
		if ( loaded.TryGetValue( name, out var known ) )
		{
			// In the editor they may have been trained again since
			if ( !Application.IsEditor || known.Checked < 2f ) return known;
			known.Checked = 0f;
			if ( Look( name ) is not { } now || now.Data == known.Data ) return known;
		}
		if ( Saved( name ) is not { } saved ) return null;
		var made = new Loaded { Data = saved.Data, Checked = 0f, Net = NeuralNet.Load( saved.Sizes, saved.Scale, saved.Data, saved.Memory, saved.Notes ).TakeUnscaled( saved.Middle, saved.Spread ) };
		if ( saved.AheadSizes is not null )
		{
			var ahead = NeuralNet.Load( saved.AheadSizes, saved.AheadScale, saved.AheadData );
			made.Ahead = new Foresight( saved.AheadIsScaled ? ahead.GiveUnscaled( saved.Middle, saved.Spread ) : ahead, saved.Sizes[0], saved.Sizes[^1], saved.Spread );
		}
		return loaded[name] = made;
	}
}
