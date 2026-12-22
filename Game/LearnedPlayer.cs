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

	/// <summary>
	/// How many numbers they can remember from one decision to the next, for as long as a round lasts. 0 means they
	/// only ever react to what's in front of them. Somebody who can only see what's in front of their eyes needs some.
	/// </summary>
	public virtual int Memory => 0;

	/// <summary>
	/// Have them predict what they'll sense next, all the time. It teaches their memory what's worth keeping, and lets
	/// them be surprised. They need a <see cref="Memory"/> for it.
	/// </summary>
	public virtual bool LooksAhead => false;

	/// <summary>
	/// How much they like being surprised, for players who should go and find things out. In practice, each decision that
	/// leads to something unexpected is worth this much. They have to look ahead.
	/// </summary>
	public virtual float Curiosity => 0f;

	/// <summary>
	/// Add the truth about things they can't see but should be trying to work out, such as where somebody is hiding. It's
	/// only used in practice, to judge their guesses. They never see it themselves.
	/// </summary>
	protected virtual void Wonder( Senses truth ) { }

	/// <summary>Their guesses at what they can't see, in the order that <see cref="Wonder"/> has them. Null if they've never learned to.</summary>
	public float[] Guess()
	{
		if ( thoughts is null || Brains.FindAhead( BrainName ) is not { Guesses: > 0 } ahead ) return null;
		return ahead.Next( thoughts, Choices, chosen )[^ahead.Guesses..].ToArray();
	}

	/// <summary>What they think is about to happen: for each step ahead, everything they'd sense, then their guesses.</summary>
	public List<float[]> Imagine( int steps )
	{
		if ( thoughts is null || Brains.FindAhead( BrainName ) is not { } ahead ) return new();
		return ahead.Imagine( Own ?? Brains.Find( BrainName ), thoughts, remembers, Choices, chosen, steps, Random.Shared );
	}

	/// <summary>How unexpected the latest moment was. 0 is just as they thought, and 1 is as if they knew nothing.</summary>
	public float Surprise { get; private set; }
	float[] expected, thoughts;

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public virtual float Patience => 0.99f;

	/// <summary>How likely each option is before they've learned anything, group after group. Equal if it's null.</summary>
	public virtual float[] Habits => null;

	/// <summary>Players with the same name share a network. The component's own name, unless you change it.</summary>
	public virtual string BrainName => GetType().Name;

	/// <summary>1 plays as well as it can. Lower makes worse choices more often. Always 1 in practice.</summary>
	[Property, Range( 0f, 1f )] public float Skill { get; set; } = 1f;

	/// <summary>
	/// Go on learning from their own life, with a network of their own, so that players who started the same
	/// grow apart. They need to be told what's good while the game's being played, just as in practice.
	/// </summary>
	[Property] public bool KeepsLearning { get; set; }

	/// <summary>Their own network, if they keep learning. Save it to have the same person back another day.</summary>
	public NeuralNet Own { get; set; }

	/// <summary>Whether it has a trained network, or is practising to get one.</summary>
	public bool HasBrain => Practice.Teaches( this ) || Brains.Find( BrainName ) is not null;

	/// <summary>Whether it plays the game for a playtest, rather than being part of it.</summary>
	internal virtual bool IsTester => false;

	readonly Senses senses = new(), truths = new();
	Record record;
	byte[] chosen;
	float[] remembers;
	LifeLearner life;
	float untilThought = -1f;

	/// <summary>Something good happened, or something bad if it's below zero. Only matters to those who are learning.</summary>
	protected void Reward( float amount )
	{
		record?.Reward( amount );
		life?.Reward( amount );
	}

	/// <summary>Their round has ended, so nothing after this is their doing. They forget everything they were remembering.</summary>
	protected void RoundOver()
	{
		record?.RoundOver();
		life?.RoundOver();
		if ( remembers is not null ) Array.Clear( remembers );
		expected = thoughts = null;
	}

	/// <summary>Lose everything they were remembering.</summary>
	protected void Forget()
	{
		record?.Forget();
		if ( remembers is not null ) Array.Clear( remembers );
	}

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

		if ( Practice.Teaches( this ) )
		{
			truths.Clear();
			Wonder( truths );
			record ??= Practice.Join( this, senses.Count, truths.Count );
			record.Decide( senses, truths, chosen );
			Act( chosen );
			return;
		}

		var brain = Own ?? Brains.Find( BrainName );
		if ( brain is null )
			return;
		if ( KeepsLearning && life is null )
		{
			brain = Own ??= brain.Copy();
			life = new LifeLearner( Own, Choices ) { Patience = Patience };
		}
		if ( brain.Sizes[0] != senses.Count )
			throw new Exception( $"{BrainName} was trained to see {brain.Sizes[0]} numbers, but Look added {senses.Count}. Train it again." );

		senses.CopyTo( brain.Input );
		if ( brain.Memory > 0 ) remembers ??= new float[brain.Memory];
		var ahead = LooksAhead ? Brains.FindAhead( BrainName ) : null;
		if ( ahead is not null && expected is not null ) Surprise = ahead.Surprise( expected, senses.All );
		var scores = brain.Think( remembers );
		// Somebody who's learning has to try things, so they never settle entirely
		var loose = MathX.Lerp( 3f, 0f, Skill.Clamp( 0f, 1f ) );
		if ( life is not null ) loose = MathF.Max( loose, 1f );
		for ( int g = 0, start = 0; g < Choices.Length; start += Choices[g++] )
			chosen[g] = (byte)Scores.Choose( scores, start, Choices[g], loose, Game.Random.Float() );
		life?.Did( chosen );
		if ( ahead is not null )
		{
			thoughts ??= new float[brain.OnItsMind.Length];
			brain.OnItsMind.CopyTo( thoughts );
			expected = ahead.Next( thoughts, Choices, chosen ).ToArray();
		}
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

	/// <summary>Blank out everything added since there were this many. For finding out how much a sense matters.</summary>
	public void Erase( int from ) => Array.Clear( values, from, Count - from );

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
