using System;
using System.Collections.Generic;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Somebody a neural network plays as: a bot, a monster, a car, or a tester for your game. Say what
/// they can see, what they can do, and what's good, and that's everything training needs. The same
/// component plays in the finished game and learns in it, because it practises in the real game.
/// </summary>
public abstract class LearnedPlayer : Component
{
	/// <summary>How many options there are, for each thing decided at once. [5, 2] could be a direction, and whether to jump.</summary>
	public abstract int[] Choices { get; }

	/// <summary>Add everything they can see, always in the same order and the same amount.</summary>
	protected abstract void Look( Senses see );

	/// <summary>Do what was decided. One option from each of <see cref="Choices"/>.</summary>
	protected abstract void Act( ReadOnlySpan<byte> chosen );

	/// <summary>Whether there's anything to decide right now. Not while they're dead or waiting, for example.</summary>
	protected virtual bool Playing => true;

	/// <summary>Seconds between decisions.</summary>
	public virtual float ThinkEvery => 0.1f;

	/// <summary>The sizes of the network's hidden layers.</summary>
	public virtual int[] Hidden => [64, 64];

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public virtual float Patience => 0.99f;

	/// <summary>Players with the same name share a network. The component's own name, unless you change it.</summary>
	public virtual string BrainName => GetType().Name;

	/// <summary>1 plays as well as it can. Lower makes worse choices more often. Always 1 in practice.</summary>
	[Property, Range( 0f, 1f )] public float Skill { get; set; } = 1f;

	/// <summary>Whether it has a trained network, or is practising to get one.</summary>
	public bool HasBrain => Practice.IsOn || Brains.Find( BrainName ) is not null;

	readonly Senses senses = new();
	Record record;
	byte[] chosen;
	float untilThought = -1f;

	/// <summary>Something good happened, or something bad if it's below zero. Only matters in practice.</summary>
	protected void Reward( float amount ) => record?.Reward( amount );

	/// <summary>Their round has ended, so nothing after this is their doing. Only matters in practice.</summary>
	protected void RoundOver() => record?.RoundOver();

	/// <summary>Keep track of a number, such as how long they lasted. The trainer shows you the average.</summary>
	protected void Note( string name, float value ) => record?.Note( name, value );

	/// <summary>Called every physics tick, before anybody's own OnFixedUpdate.</summary>
	internal void Tick( float delta )
	{
		// Start at different moments, so they don't all think on the same tick
		if ( untilThought < 0f )
			untilThought = Game.Random.Float( 0f, ThinkEvery );

		untilThought -= delta;
		if ( untilThought > 0.0001f || !Playing )
			return;
		untilThought += ThinkEvery;
		if ( untilThought < 0f )
			untilThought = ThinkEvery;

		senses.Clear();
		Look( senses );
		chosen ??= new byte[Choices.Length];

		if ( Practice.IsOn )
		{
			record ??= Practice.Join( this, senses.Count );
			record.Decide( senses, chosen );
			Act( chosen );
			return;
		}

		var brain = Brains.Find( BrainName );
		if ( brain is null )
			return;
		if ( brain.Sizes[0] != senses.Count )
			throw new Exception( $"{BrainName} was trained to see {brain.Sizes[0]} numbers, but Look added {senses.Count}. Train it again." );

		senses.CopyTo( brain.Input );
		var scores = brain.Think();
		for ( int g = 0, start = 0; g < Choices.Length; start += Choices[g++] )
			chosen[g] = (byte)Scores.Choose( scores, start, Choices[g], MathX.Lerp( 3f, 0f, Skill.Clamp( 0f, 1f ) ), Game.Random.Float() );
		Act( chosen );
	}

	protected override void OnDestroy() => record?.Leave();
}

/// <summary>What a player can see, as a list of numbers. Any size of number will do, because training works out the scale.</summary>
public sealed class Senses
{
	float[] values = new float[32];

	public int Count { get; private set; }

	internal void Clear() => Count = 0;
	internal void CopyTo( float[] to ) => Array.Copy( values, to, Count );
	internal ReadOnlySpan<float> All => values.AsSpan( 0, Count );

	public void Add( float value )
	{
		if ( Count == values.Length )
			Array.Resize( ref values, Count * 2 );
		values[Count++] = float.IsFinite( value ) ? value : 0f;
	}

	public void Add( bool value ) => Add( value ? 1f : 0f );
	public void Add( Vector2 value ) { Add( value.x ); Add( value.y ); }
	public void Add( Vector3 value ) { Add( value.x ); Add( value.y ); Add( value.z ); }
	public void Add( ReadOnlySpan<float> all ) { foreach ( var value in all ) Add( value ); }
}

/// <summary>Gives every learned player its turn to think.</summary>
public sealed class LearnedPlayers : GameObjectSystem<LearnedPlayers>
{
	readonly List<LearnedPlayer> players = new();

	public LearnedPlayers( Scene scene ) : base( scene )
	{
		Listen( Stage.StartFixedUpdate, 0, Think, "Learned players" );
		Listen( Stage.StartUpdate, 0, () => Practice.Frame( Scene ), "Practice" );
	}

	void Think()
	{
		players.Clear();
		Scene.GetAll( players );
		foreach ( var player in players )
			if ( player.IsValid() && player.Active )
				player.Tick( Time.Delta );
	}
}
