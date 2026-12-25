using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace Sandbrain;

/// <summary>
/// What it says on a network's package: who it is, what it was taught and how, and how good it is. <see cref="Read"/> reads one without
/// loading the network, and printing it says it all nicely.
/// </summary>
public sealed class Label
{
	public string Name = "";

	/// <summary>
	/// The first number goes up when what it sees, what it decides or the game's rules have changed, so the one before can't take its place.
	/// The second goes up each time it's been taught more.
	/// </summary>
	public int Major = 1, Minor;
	public string Version => $"{Major}.{Minor}";

	/// <summary>What the whole file came to when it was packaged.</summary>
	internal string Check = "";

	/// <summary>See <see cref="NeuralNet.Id"/>. The parent is the one it was taught on from, or empty if it started from nothing.</summary>
	public string Id = "", Parent = "";

	/// <summary>What it was taught, which is the network's to say.</summary>
	public Parts Sees = [], Decides = [];
	public string Rules = "";

	/// <summary>How it thinks.</summary>
	public Plan Plan;

	/// <summary>How it was taught, and how good it is, by whatever tests the game has.</summary>
	public Dictionary<string, string> Taught = new();
	public Dictionary<string, double> Results = new();

	/// <summary>A line about it for people.</summary>
	public string About = "";

	/// <summary>Read what it says on a package, and close it again. Whether that's still so is only found out by loading it.</summary>
	public static Label Read( Stream package )
	{
		using ( package ) return Package.Header( package ).Label;
	}

	/// <summary>Everything it says, as names and texts.</summary>
	internal IEnumerable<(string, string)> Says() =>
	[
		("name", Name), ("version", Version), ("id", Id), ("parent", Parent), ("about", About), ("rules", Rules), ("sees", $"{Sees}"), ("decides", $"{Decides}"),
		("thinks", Plan.Words), ("plan", $"{Plan}"), .. Taught.Select( t => ($"taught {t.Key}", t.Value) ), .. Results.Select( r => ($"result {r.Key}", r.Value.ToString( CultureInfo.InvariantCulture )) )
	];

	internal static Label From( IReadOnlyDictionary<string, string> says )
	{
		string Get( string what ) => says.TryGetValue( what, out var x ) ? x : "";
		IEnumerable<(string Name, string Text)> All( string kind ) => says.Where( x => x.Key.StartsWith( kind ) ).Select( x => (x.Key[kind.Length..], x.Value) );
		var version = Get( "version" ).Split( '.' ).Select( int.Parse ).ToArray();
		return new Label
		{
			Name = Get( "name" ), Major = version[0], Minor = version[1], Id = Get( "id" ), Check = Get( "check" ), Parent = Get( "parent" ), About = Get( "about" ), Rules = Get( "rules" ),
			Sees = Parts.From( Get( "sees" ) ), Decides = Parts.From( Get( "decides" ) ), Plan = Plan.From( Get( "plan" ), Get( "thinks" ) ),
			Taught = All( "taught " ).ToDictionary( x => x.Name, x => x.Text ), Results = All( "result " ).ToDictionary( x => x.Name, x => double.Parse( x.Text, CultureInfo.InvariantCulture ) )
		};
	}

	public override string ToString()
	{
		string List( IEnumerable<string> all ) => string.Join( ", ", all );
		return string.Join( "\n", new[]
		{
			("", $"{Name} {Version} ({Id})"), ("", About), ("sees", $"{Sees}, which is {Sees.Total} numbers"), ("decides", $"{Decides}"),
			("thinks", Plan?.Words ?? ""), ("rules", Rules), ("taught", List( [.. Parent == "" ? [] : new[] { $"on from {Parent}" }, .. Taught.Select( t => $"{t.Key} {t.Value}" )] )),
			("results", List( Results.Select( r => $"{r.Key} {r.Value:0.###}" ) ))
		}.Where( x => x.Item2 != "" ).Select( x => x.Item1 == "" ? x.Item2 : $"  {x.Item1,-10} {x.Item2}" ) );
	}
}

/// <summary>
/// The file a network goes in, with its <see cref="Label"/>. It's laid out as safetensors, which other programs can open: how long the header
/// is in 8 bytes, the header as JSON, and then all the numbers. The label has a check of the whole file in it, itself included.
/// </summary>
public static class Package
{
	const string Format = "s&brain 1";
	static readonly (string Type, int Size)[] types = [("F16", 2), ("F32", 4), ("F64", 8), ("I32", 4)];
	static int TypeOf( Array all ) => all switch { short[] => 0, float[] => 1, double[] => 2, int[] => 3, _ => throw new ArgumentException( "Only 16-bit fractions, floats, doubles and ints can be packaged" ) };

	/// <summary>The name for somebody's file.</summary>
	public static string FileFor( string name ) => string.Concat( name.Select( c => char.IsLetterOrDigit( c ) || c is ' ' or '-' or '_' ? $"{c}" : $"({(int)c:x})" ) ) + ".safetensors";

	/// <summary>Numbers as 16-bit fractions, which is as fine as weights need to be. If any are too large for that, they stay as they are.</summary>
	internal static Array Brief( float[] all ) => all.Any( x => MathF.Abs( x ) > 65000f ) ? all : all.Select( x => BitConverter.HalfToInt16Bits( (Half)x ) ).ToArray();

	/// <summary>A few letters and digits that would be others if anything in these were different.</summary>
	internal static string Print( params byte[][] all ) => Convert.ToHexString( SHA256.HashData( all.SelectMany( x => x ).ToArray() ) )[..12].ToLowerInvariant();
	static string Checked( string check ) => $"\"check\":\"{check}\"";

	internal static byte[] Seal( Label label, IEnumerable<(string Name, int[] Shape, Array All)> pieces )
	{
		var (says, header, numbers) = (new JsonObject { ["format"] = Format, ["check"] = "" }, new JsonObject(), new MemoryStream());
		foreach ( var (what, text) in label.Says() ) says[what] = text;
		header["__metadata__"] = says;

		// The widest numbers go first, so that they all start at a multiple of their size
		foreach ( var (name, shape, all) in pieces.OrderByDescending( x => types[TypeOf( x.All )].Size ) )
		{
			var (bytes, start) = (new byte[Buffer.ByteLength( all )], numbers.Length);
			Buffer.BlockCopy( all, 0, bytes, 0, bytes.Length );
			numbers.Write( bytes, 0, bytes.Length );
			header[name] = new JsonObject { ["dtype"] = types[TypeOf( all )].Type, ["shape"] = new JsonArray( shape.Select( n => (JsonNode)n ).ToArray() ), ["data_offsets"] = new JsonArray( start, numbers.Length ) };
		}
		var (json, all_) = (header.ToJsonString(), numbers.ToArray());
		json = json.Replace( Checked( "" ), Checked( Print( Encoding.ASCII.GetBytes( json ), all_ ) ) );
		json = json.PadRight( (json.Length + 7) / 8 * 8 );
		var length = new byte[8];
		BinaryPrimitives.WriteInt64LittleEndian( length, json.Length );
		return [.. length, .. Encoding.ASCII.GetBytes( json ), .. all_];
	}

	/// <summary>What a package says about itself and its pieces, and where its numbers start.</summary>
	internal static (Label Label, JsonObject Pieces, string Json) Header( Stream package )
	{
		var length = new byte[8];
		if ( package.Length < 8 || package.Read( length, 0, 8 ) < 8 || BinaryPrimitives.ReadInt64LittleEndian( length ) is not (> 1 and < 10_000_000 and var long_) ) throw new ArgumentException( "That isn't a network's package" );
		if ( package.Length < 8 + long_ ) throw new ArgumentException( "Only the start of the package is here" );
		var format = "something else";
		try
		{
			var bytes = new byte[long_];
			package.ReadExactly( bytes, 0, bytes.Length );
			var json = Encoding.ASCII.GetString( bytes );
			var header = JsonNode.Parse( json ).AsObject();
			var says = header["__metadata__"]?.AsObject().ToDictionary( x => x.Key, x => (string)x.Value ) ?? new();
			format = says.GetValueOrDefault( "format", format );
			header.Remove( "__metadata__" );
			if ( format == Format ) return (Label.From( says ), header, json.TrimEnd( ' ' ).Replace( Checked( says.GetValueOrDefault( "check" ) ), Checked( "" ) ));
		}
		catch ( Exception e ) { throw new ArgumentException( $"The package's label can't be read: {e.Message}" ); }
		throw new ArgumentException( $"This isn't a package that s&brain {SandbrainVersion.Current} knows. It says it's {format}, and not {Format}" );
	}

	internal static (Label Label, Dictionary<string, (int[] Shape, Array All)> Pieces) Open( byte[] bytes )
	{
		var (label, header, json) = Header( new MemoryStream( bytes ) );
		var start = 8 + (int)BinaryPrimitives.ReadInt64LittleEndian( bytes );
		if ( Print( Encoding.ASCII.GetBytes( json ), bytes[start..] ) != label.Check ) throw new ArgumentException( $"{label.Name} {label.Version} has been changed or damaged since it was packaged, or only part of it is here" );
		var pieces = new Dictionary<string, (int[], Array)>();
		foreach ( var (name, about) in header )
		{
			var (type, shape, from, to) = (Array.FindIndex( types, t => t.Type == (string)about["dtype"] ), about["shape"].AsArray().Select( n => (int)n ).ToArray(), (long)about["data_offsets"][0], (long)about["data_offsets"][1]);
			if ( type < 0 || from < 0 || to > bytes.Length - start || shape.Any( n => n < 0 ) || to - from != shape.Aggregate( (long)types[type].Size, ( a, n ) => a * n ) ) throw new ArgumentException( $"There's something wrong with {name} in {label.Name} {label.Version}" );
			var count = (int)(to - from) / types[type].Size;
			Array all = type switch { 0 => new short[count], 1 => new float[count], 2 => new double[count], _ => new int[count] };
			Buffer.BlockCopy( bytes, start + (int)from, all, 0, (int)(to - from) );
			pieces[name] = (shape, all is short[] brief ? brief.Select( x => (float)BitConverter.Int16BitsToHalf( x ) ).ToArray() : all);
		}
		return (label, pieces);
	}
}
