using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Sandbox;

namespace Sandbrain;

/// <summary>Has the game played over and over by an <see cref="Explorer"/>, and writes down what came of it.</summary>
internal sealed class Playtest : Practice.ITester
{
	/// <summary>What the playtest program found out by reading the game's code.</summary>
	public sealed class Settings
	{
		/// <summary>Which object the player is, if it isn't obvious.</summary>
		public string Player { get; set; }

		/// <summary>The most game time one play can take.</summary>
		public float Seconds { get; set; } = 240f;
		public Button[] Buttons { get; set; } = [];

		/// <summary>The game's own types, and those of them that read the buttons.</summary>
		public string[] Types { get; set; } = [];
		public string[] Readers { get; set; } = [];

		/// <summary>guided, learned, curious or random.</summary>
		public string Mode { get; set; } = "guided";
	}

	public sealed class Button
	{
		public string Name { get; set; }

		/// <summary>The key people press for it.</summary>
		public string Key { get; set; }

		/// <summary>The game looks at whether it's down, so it may need holding.</summary>
		public bool Hold { get; set; }

		/// <summary>Like running or crouching, which are only any use on the move.</summary>
		public bool WhileMoving { get; set; }
	}

	public static Playtest Current { get; private set; }

	/// <summary>How often each prompt has been answered, in every play so far.</summary>
	public readonly Dictionary<string, int> Answered = new();

	public readonly Settings Options;
	public readonly Facts Facts;
	public Ground Ground { get; private set; }
	public Play Play { get; private set; }

	readonly string me = Guid.NewGuid().ToString( "N" )[..8];
	int sent, sentSpots, plays;
	Scene surveyed;

	Playtest( Settings options ) => (Options, Facts) = (options, new Facts( options.Types ));

	internal static void Begin()
	{
		if ( Current is not null || !Application.IsHeadless || FileSystem.Data.ReadJsonOrDefault<Settings>( "sandbrain/playtest.json" ) is not { } options )
			return;
		Practice.Tester = Current = new Playtest( options );
	}

	public void Before( Scene copy )
	{
		if ( Play is not null ) return;
		using var _ = copy.Push();
		Play = new Play( this, copy );
	}

	public void After( Scene copy )
	{
		using var _ = copy.Push();
		Play.After( Practice.FrameTime );
	}

	public bool HasFinished( Scene copy )
	{
		if ( !Play.Over ) return false;
		Send();
		Play = null;
		return true;
	}

	/// <summary>Find where players can walk, the first time and whenever the level turns out to have changed.</summary>
	public void Survey( Scene scene, Vector3 feet, PlayerController controller )
	{
		if ( surveyed == scene ) return;
		surveyed = scene;
		if ( Ground is not null && Ground.StillFits( scene ) ) return;
		var again = Ground is not null;
		Ground = new Ground();
		sentSpots = 0;
		if ( controller.IsValid() )
			(Ground.Radius, Ground.Height, Ground.JumpHeight) = (controller.BodyRadius, controller.BodyHeight, MathF.Max( 18f, controller.JumpSpeed * controller.JumpSpeed / (2f * MathF.Max( 1f, scene.PhysicsWorld.Gravity.Length )) - 4f ));
		Ground.Explore( scene, feet );
		if ( !again )
			Post( "place", new
			{
				Start = new[] { feet.x, feet.y, feet.z },
				Player = Play.Player.Name,
				ClosedOff = Ground.ClosedOff( scene ).Select( Numbers ).ToArray(),
				Names = scene.GetAllObjects( true ).Where( o => o.Name.Length > 1 && o.WorldPosition != Vector3.Zero ).Take( 4000 ).Select( o => new { o.Name, At = Numbers( o.GetBounds().Center ) } ).ToArray()
			} );
	}

	static int[] Numbers( Vector3 v ) => [(int)v.x, (int)v.y, (int)v.z];

	void Send()
	{
		plays++;
		var spots = Ground?.Spots ?? new();
		Post( "play", new
		{
			Play.Time, Play.Problems, Play.Happened, Play.Began, Play.Falls,
			Finish = Play.Finish,
			Been = Play.Been.Select( b => new[] { b.Key.Number, MathF.Round( b.Value, 1 ) } ).ToArray(),
			CouldBe = plays % 5 == 1 ? Facts.CouldBe().Distinct().ToArray() : [],
			NewMap = sentSpots == 0,
			Spots = spots.Skip( sentSpots ).Select( s => new { At = Numbers( s.Position ), Ways = s.Ways.Select( w => w.To.Number ).ToArray() } ).ToArray(),
			Tries = spots.Where( s => s.Visits == 0 && s.Tries > 0 ).Select( s => new[] { s.Number, s.Tries } ).ToArray()
		} );
		sentSpots = spots.Count;
	}

	void Post( string kind, object what )
	{
		var words = Encoding.UTF8.GetBytes( Json.Serialize( what ) );
		var bytes = new byte[words.Length + 4];
		BitConverter.TryWriteBytes( bytes.AsSpan( 0, 4 ), bytes.Length );
		words.CopyTo( bytes, 4 );
		FileSystem.Data.WriteAllBytes( $"sandbrain/{kind}_{me}_{sent++}.bin", bytes );
	}
}

/// <summary>Works the controls at the right moments in each frame.</summary>
public sealed class PlaytestSystem : GameObjectSystem<PlaytestSystem>
{
	public PlaytestSystem( Scene scene ) : base( scene )
	{
		Playtest.Begin();
		if ( Playtest.Current is null ) return;
		Listen( Stage.StartFixedUpdate, 1, () => { if ( Mine( out var play ) ) { Keys.NextTick(); play.Tick(); } }, "Playtest" );
		Listen( Stage.StartUpdate, 1, () => { if ( Mine( out var play ) ) { Keys.NextFrame(); play.Frame( Time.Delta ); } }, "Playtest" );
	}

	bool Mine( out Play play ) => (play = Playtest.Current.Play) is not null && play.Scene == Scene;
}
