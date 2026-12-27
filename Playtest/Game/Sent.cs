using System.Collections.Generic;

namespace Sandbrain;

// What the playtest program and the games it starts say to each other. Both of them have this file

/// <summary>What the playtest program found out by reading the game's code, and what it was asked for.</summary>
internal sealed class TesterSettings
{
	/// <summary>Which object the player is, if it isn't obvious.</summary>
	public string Player { get; set; }

	/// <summary>The most game time one play can take.</summary>
	public float Seconds { get; set; } = 240f;
	public Button[] Buttons { get; set; } = [];

	/// <summary>The game's own types, and those of them that read the buttons.</summary>
	public string[] Types { get; set; } = [];
	public string[] Readers { get; set; } = [];

	/// <summary>guided or random.</summary>
	public string Mode { get; set; } = "guided";
}

internal sealed class Button
{
	public string Name { get; set; }

	/// <summary>The key people press for it, to recognise prompts such as "Hold E".</summary>
	public string Key { get; set; }

	/// <summary>The game looks at whether it's down, so it may need holding.</summary>
	public bool Hold { get; set; }

	/// <summary>Like running or crouching, which are only any use on the move.</summary>
	public bool WhileMoving { get; set; }
}

/// <summary>What can be wrong with a game.</summary>
internal static class Faults
{
	public const string Stuck = "Stuck in place", Nothing = "Controls do nothing", Fell = "Fell out of the world", Nobody = "No player";
}

/// <summary>Something that looks like a fault.</summary>
internal sealed class Problem
{
	public string Kind { get; set; }
	public float Time { get; set; }
	public float[] Where { get; set; }
	public string[] State { get; set; }
	public float[][] Trail { get; set; }
}

/// <summary>How one play went. Places are the numbers of spots, in the order that this game found them.</summary>
internal sealed class PlaySent
{
	/// <summary>What it says happened when a play ended by going to another scene, before the name of the scene.</summary>
	public const string WentTo = "Scene = ";

	public float Time { get; set; }
	public List<Problem> Problems { get; set; }
	public Dictionary<string, float> Happened { get; set; }

	/// <summary>What was already so when it started, how often the player fell a long way, and the spot they finished in.</summary>
	public string[] Began { get; set; }
	public int Falls { get; set; }
	public int Finish { get; set; }

	/// <summary>Each spot they went to and how long they were there, and each they've set out for without getting there and how often.</summary>
	public float[][] Been { get; set; }
	public int[][] Tries { get; set; }
	public string[] CouldBe { get; set; }

	/// <summary>Spots that weren't known before. If the map's new, the numbering starts again.</summary>
	public bool NewMap { get; set; }
	public SpotSent[] Spots { get; set; }
}
internal sealed class SpotSent { public int[] At { get; set; } public int[] Ways { get; set; } }

/// <summary>What the level's like.</summary>
internal sealed class PlaceSent
{
	public string Player { get; set; }
	public float[] Start { get; set; }
	public int[][] ClosedOff { get; set; }
	public Named[] Names { get; set; }
}
internal sealed class Named { public string Name { get; set; } public int[] At { get; set; } }
