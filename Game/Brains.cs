using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// The trained networks that come with this game. They're the files in Code/Sandbrain/Brains, which s&amp;box puts in the game when it's
/// published or exported, along with everything else in there that isn't code.
/// </summary>
public static class Brains
{
	/// <summary>Where they are: as it's called in the project, or in small letters, because that's what publishing makes of all names.</summary>
	const string Folder = "Sandbrain/Brains";
	static (string Folder, string[] Files) Here()
	{
		foreach ( var folder in new[] { Folder.ToLowerInvariant(), Folder } )
			if ( FileSystem.Mounted.FindFile( folder, "*.safetensors" ).ToArray() is { Length: > 0 } files ) return (folder, files);
		return (Folder, []);
	}
	sealed class Loaded { public NeuralNet Net; public RealTimeSince Checked; }
	static readonly Dictionary<string, Loaded> loaded = new();

	/// <summary>What it says about every one there is, by name. It opens them all to find out, so keep the list if you need it often.</summary>
	public static IReadOnlyList<Label> All => Here() is var (folder, all) ? all.Select( f => Label.Read( FileSystem.Mounted.OpenRead( $"{folder}/{f}" ) ) )
		.OrderBy( l => l.Name.Length ).ThenBy( l => l.Name ).ToList() : [];

	/// <summary>What this kind of player knows, or null if it hasn't been trained. Everyone of the kind shares it. <see cref="NeuralNet.For"/> says whether it still fits the game.</summary>
	public static NeuralNet Find( string name )
	{
		// In the editor, one can turn up or be trained again while the game's running
		if ( loaded.TryGetValue( name, out var known ) && ((known.Net is not null && !Application.IsEditor) || known.Checked < 2f) ) return known.Net;
		known ??= loaded[name] = new Loaded();
		known.Checked = 0f;
		var (files, (folder, all)) = (FileSystem.Mounted, Here());
		if ( all.FirstOrDefault( f => f.Equals( Package.FileFor( name ), StringComparison.OrdinalIgnoreCase ) ) is not { } file ) return known.Net;
		var path = $"{folder}/{file}";
		if ( known.Net?.Id != Label.Read( files.OpenRead( path ) ).Id ) known.Net = NeuralNet.Load( files.ReadAllBytes( path ).ToArray() );
		return known.Net;
	}
}
