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

	/// <summary>The usual middle and spread of each number players see.</summary>
	public abstract float[] Middle { get; }
	public abstract float[] Spread { get; }
}

/// <summary>The trained networks in this game.</summary>
public static class Brains
{
	static readonly Dictionary<string, NeuralNet> loaded = new();

	/// <summary>The network for this kind of player, or null if it hasn't been trained. Everyone of the kind shares it.</summary>
	public static NeuralNet Find( string name )
	{
		if ( loaded.TryGetValue( name, out var net ) )
			return net;

		var saved = TypeLibrary.GetTypes<SavedBrain>().Where( t => !t.IsAbstract ).Select( t => t.Create<SavedBrain>() ).FirstOrDefault( b => b.Name == name );
		return loaded[name] = saved is null ? null : NeuralNet.Load( saved.Sizes, saved.Scale, saved.Data ).TakeUnscaled( saved.Middle, saved.Spread );
	}
}
