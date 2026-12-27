using System;
using Sandbrain;

/// <summary>A footballer. This is everything training needs to know: what they see, what they can do, and what's good.</summary>
public sealed class Striker : LearnedPlayer
{
	public const float Size = 36f;
	const float Push = 60f * 900f, Kick = 420f;

	public Pitch Pitch { get; set; }
	public Rigidbody Body { get; set; }

	/// <summary>1 to score at the far end, -1 at the near one.</summary>
	public float Attacks { get; set; }

	int run;
	float sinceKick, lastGap;
	bool ReadyToKick => sinceKick > 0.5f;

	// Stand still or run in one of eight directions, and kick or don't
	public override Parts Choices => [("run", 9), ("kick", 2)];

	/// <summary>Both teams see the pitch as if they were attacking the far end, so they can share a brain.</summary>
	Vector3 Turned( Vector3 v ) => v * new Vector3( Attacks, Attacks, 1f );

	protected override void Look( Senses see )
	{
		var ball = Pitch.Ball;
		see.Add( "me", Turned( WorldPosition - Pitch.WorldPosition ) );
		see.Add( "me", Turned( Body.Velocity ) );
		see.Add( "ball", Turned( ball.WorldPosition - WorldPosition ) );
		see.Add( "ball", Turned( ball.WorldPosition - Pitch.WorldPosition ) );
		see.Add( "ball", Turned( ball.Velocity ) );
		see.Add( "ready to kick", ReadyToKick );
		foreach ( var ours in new[] { true, false } )
		{
			foreach ( var other in Pitch.Strikers )
			{
				if ( other == this || (other.Attacks == Attacks) != ours ) continue;
				see.Add( ours ? "team" : "opponents", Turned( other.WorldPosition - WorldPosition ) );
				see.Add( ours ? "team" : "opponents", Turned( other.Body.Velocity ) );
			}
		}
	}

	protected override void Act( ReadOnlySpan<byte> chosen )
	{
		run = chosen[0];
		var towards = Pitch.Ball.WorldPosition - WorldPosition;
		if ( chosen[1] == 1 && ReadyToKick && towards.Length < Size + Pitch.BallSize + 18f )
		{
			sinceKick = 0f;
			Pitch.Ball.Velocity += towards.WithZ( 0f ).Normal * Kick + Vector3.Up * 60f;
		}

		// A little encouragement for getting to the ball, and for it going the right way. Goals are rare
		// for beginners, and without this they'd have nothing to learn from until the first one
		var gap = towards.Length;
		if ( lastGap > 0f ) Reward( (lastGap - gap) * 0.0004f );
		lastGap = gap;
		Reward( Turned( Pitch.Ball.Velocity ).x * 0.00006f );
	}

	protected override void OnFixedUpdate()
	{
		sinceKick += Time.Delta;
		if ( run == 0 )
			return;
		var angle = (run - 1) * MathF.PI / 4f;
		Body.ApplyForce( Turned( new Vector3( MathF.Cos( angle ), MathF.Sin( angle ), 0f ) ) * Push );
	}

	/// <param name="result">1 for a goal, -1 for letting one in, 0 for neither.</param>
	public void Finished( float result, float seconds )
	{
		Reward( result );
		if ( Attacks > 0f )
		{
			Note( "goals a round", MathF.Abs( result ) );
			Note( "seconds", seconds );
		}
		RoundOver();
		run = 0;
		lastGap = 0f;
	}
}
