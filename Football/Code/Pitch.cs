using System;
using System.Collections.Generic;

/// <summary>
/// Two-a-side football where everything is physics: the players are pushed about by forces, and the
/// ball goes wherever it's knocked. There's no simple way to copy a game like this outside the engine,
/// so the players learn it in the real one. Everything's built in code, from this one component.
/// </summary>
public sealed class Pitch : Component
{
	public const float Length = 1600f, Width = 1000f, GoalWidth = 340f, BallSize = 26f;
	const float LongestRound = 25f;

	[Property, Range( 1, 5 )] public int PlayersEach { get; set; } = 2;

	public Rigidbody Ball { get; private set; }
	public List<Striker> Strikers { get; } = new();
	public int RedGoals { get; private set; }
	public int BlueGoals { get; private set; }

	float roundTime;

	protected override void OnStart()
	{
		var wall = new Color( 0.75f, 0.75f, 0.78f );
		var beside = (Width - GoalWidth) * 0.5f;
		Block( new Vector3( 0f, 0f, -10f ), new Vector3( Length + 400f, Width + 200f, 20f ), new Color( 0.2f, 0.45f, 0.22f ) );
		foreach ( var side in new[] { -1f, 1f } )
		{
			Block( new Vector3( 0f, side * (Width * 0.5f + 10f), 40f ), new Vector3( Length, 20f, 80f ), wall );
			foreach ( var part in new[] { -1f, 1f } )
				Block( new Vector3( side * (Length * 0.5f + 10f), part * (GoalWidth + beside) * 0.5f, 40f ), new Vector3( 20f, beside, 80f ), wall );
			// The back of each goal
			Block( new Vector3( side * (Length * 0.5f + 110f), 0f, 40f ), new Vector3( 20f, GoalWidth, 80f ), side < 0f ? Color.Red : Color.Blue );
			foreach ( var part in new[] { -1f, 1f } )
				Block( new Vector3( side * (Length * 0.5f + 60f), part * (GoalWidth * 0.5f + 10f), 40f ), new Vector3( 120f, 20f, 80f ), wall );
		}

		Ball = Body( "Ball", BallSize, 8f, Color.White );
		Ball.LinearDamping = 0.35f;
		Ball.AngularDamping = 0.5f;

		for ( var i = 0; i < PlayersEach * 2; i++ )
		{
			var red = i % 2 == 0;
			var body = Body( red ? "Red" : "Blue", Striker.Size, 60f, red ? Color.Red : Color.Blue );
			body.LinearDamping = 1.5f;
			var striker = body.GameObject.AddComponent<Striker>();
			(striker.Pitch, striker.Body, striker.Attacks) = (this, body, red ? 1f : -1f);
			Strikers.Add( striker );
		}
		KickOff();
	}

	void KickOff()
	{
		roundTime = 0f;
		Place( Ball, new Vector3( Game.Random.Float( -150f, 150f ), Game.Random.Float( -300f, 300f ), BallSize ) );
		foreach ( var striker in Strikers )
			Place( striker.Body, new Vector3( -striker.Attacks * Game.Random.Float( 250f, 650f ), Game.Random.Float( -400f, 400f ), Striker.Size ) );
	}

	void Place( Rigidbody body, Vector3 position )
	{
		body.WorldPosition = WorldPosition + position;
		body.Velocity = body.AngularVelocity = Vector3.Zero;
		body.Transform.ClearInterpolation();
	}

	protected override void OnFixedUpdate()
	{
		roundTime += Time.Delta;
		var x = Ball.WorldPosition.x - WorldPosition.x;
		var goal = MathF.Abs( x ) > Length * 0.5f + BallSize;
		if ( !goal && roundTime < LongestRound )
			return;

		if ( goal && x > 0f ) RedGoals++;
		if ( goal && x < 0f ) BlueGoals++;
		foreach ( var striker in Strikers )
			striker.Finished( goal ? MathF.Sign( x ) * striker.Attacks : 0f, roundTime );
		KickOff();
	}

	GameObject Block( Vector3 position, Vector3 size, Color color )
	{
		var go = new GameObject( GameObject, true, "Block" );
		go.LocalPosition = position;
		var look = go.AddComponent<ModelRenderer>();
		look.Model = Model.Load( "models/dev/box.vmdl" );
		look.Tint = color;
		go.LocalScale = size / look.Model.Bounds.Size;
		var collider = go.AddComponent<BoxCollider>();
		collider.Scale = look.Model.Bounds.Size;
		collider.Center = look.Model.Bounds.Center;
		collider.Static = true;
		return go;
	}

	Rigidbody Body( string name, float radius, float mass, Color color )
	{
		var go = new GameObject( GameObject, true, name );
		var look = go.AddComponent<ModelRenderer>();
		look.Model = Model.Load( "models/dev/sphere.vmdl" );
		look.Tint = color;
		go.LocalScale = radius * 2f / look.Model.Bounds.Size.x;
		var collider = go.AddComponent<SphereCollider>();
		collider.Radius = look.Model.Bounds.Size.x * 0.5f;
		collider.Elasticity = 0.6f;
		var body = go.AddComponent<Rigidbody>();
		body.MassOverride = mass;
		return body;
	}
}
