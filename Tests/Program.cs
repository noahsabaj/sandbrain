using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Sandbrain;

var failed = false;
// What's wrong with something, in its own words
string Said( Action what ) { try { what(); return "nothing"; } catch ( ArgumentException e ) { return e.Message; } }
void Check( string name, bool ok, string detail ) { failed |= !ok; Console.WriteLine( $"{(ok ? "ok  " : "FAIL")} {name}: {detail}" ); }

var random = new Random( 4 );
int[] sizes = [50, 33, 17, 11];
float[] Some( int count, int zeros = 0 ) => Enumerable.Range( 0, count ).Select( _ => random.Next( 100 ) < zeros ? 0f : random.NextSingle() * 2f - 1f ).ToArray();
double Apart( float[] a, float[] b ) => a.Zip( b, ( x, y ) => Math.Abs( x - y ) ).Max();

// Against the simplest possible version
float[] Simple( float[] w, float[] x )
{
	var read = 0;
	for ( var l = 0; l < sizes.Length - 1; l++ )
	{
		var y = new float[sizes[l + 1]];
		for ( var o = 0; o < y.Length; o++ ) for ( var i = 0; i < x.Length; i++ ) y[o] += w[read++] * x[i];
		for ( var o = 0; o < y.Length; o++ ) y[o] += w[read++];
		x = l == sizes.Length - 2 ? y : y.Select( MathF.Tanh ).ToArray();
	}
	return x;
}
var p = new NeuralNet( sizes, 3 ).GetParameters(); p = p.Zip( Some( p.Length ), ( a, b ) => a + b * 0.15f ).ToArray();
var net = new NeuralNet( sizes, p ); var one = new Thinker( net );
var worst = Enumerable.Range( 0, 50 ).Max( _ => { var x = Some( sizes[0], 30 ); x.CopyTo( one.Input, 0 ); return Apart( Simple( p, x ), one.Think() ); } );
Check( "thinking matches a simple version", worst < 1e-5, $"largest difference {worst:0.0e+0}" );
for ( var i = 0; i < sizes[0]; i++ ) one.Input[i] = random.NextSingle() * 20000f - 10000f;
Check( "huge inputs don't overflow", one.Think().All( float.IsFinite ), "all outputs are numbers" );
{
	var file = net.Save( new Label() ); var off = p.Zip( NeuralNet.Load( file ).GetParameters(), ( a, b ) => Math.Abs( a - b ) / Math.Max( Math.Abs( a ), 1e-3 ) ).Max();
	Check( "saving and loading", off <= 1 / 2048.0, $"{file.Length / 1024f:0.0} KB for {p.Length:N0} weights, each to within {off:0.00%} of what it was" );
}
{
	// Any number of characters on any number of threads can think with the same network, and each only remembers what it saw itself
	var shared = new NeuralNet( sizes, 12, memory: 8, notes: 2 ); var seen = Enumerable.Range( 0, 64 ).Select( _ => Enumerable.Range( 0, 40 ).Select( _ => Some( 50 ) ).ToArray() ).ToArray();
	float[] Live( float[][] all ) { var t = new Thinker( shared ); foreach ( var x in all ) { x.CopyTo( t.Input, 0 ); t.Think(); } return [.. t.Output, .. t.Remembered]; }
	var alone = seen.Select( Live ).ToArray(); var crowd = seen.AsParallel().AsOrdered().WithDegreeOfParallelism( 8 ).Select( Live ).ToArray();
	Check( "characters who share a network keep out of each other's heads", alone.Zip( crowd, ( a, b ) => a.SequenceEqual( b ) ).All( x => x ), "64 of them on 8 threads, exactly the same as one after another" );
}

{
	// Positions in the thousands beside something that never changes
	var (middle, spread) = (Enumerable.Range( 0, 50 ).Select( i => i < 3 ? 3000f : 0f ).ToArray(), Enumerable.Range( 0, 50 ).Select( i => i < 3 ? 20f : i == 3 ? 0.01f : 1f ).ToArray());
	var mixed = net.Taking( middle, spread ); var (a, b) = (new Thinker( mixed ), new Thinker( NeuralNet.Load( mixed.Save( new Label() ) ) ));
	var v = Some( 50 ).Select( ( v, i ) => i == 3 ? 0f : v ).ToArray(); v.Select( ( v, i ) => middle[i] + v * spread[i] ).ToArray().CopyTo( a.Input, 0 ); a.Input.CopyTo( b.Input, 0 );
	var (exact, saved) = (Apart( Simple( p, v ), a.Think() ), Apart( a.Output, b.Think() ));
	Check( "one that takes in things of all sizes survives being saved", exact < 1e-5 && saved < 2e-3, $"off by {exact:0.0e+0} to begin with, and {saved:0.0e+0} after being saved" );
}

// The learning direction, against slopes measured by nudging each weight. One Adam step moves every
// weight by about the rate, against its slope, so signs are what can be compared from outside.
{
	var x = Some( sizes[0] );
	double Loss( float[] w ) { var y = Simple( w, x ); return Math.Log( y.Sum( v => Math.Exp( v ) ) ) - y[6]; }
	var trainer = new NetTrainer( net ) { Rate = 1e-3f }; var bystander = new Thinker( net ); x.CopyTo( bystander.Input, 0 ); var before = bystander.Think().ToArray();
	x.CopyTo( trainer.Pupil.Input, 0 ); trainer.Pupil.Think(); trainer.LearnChoices( [11], [6] ); trainer.Step();
	var after = trainer.Net.GetParameters(); int right = 0, total = 0;
	for ( var i = 0; i < p.Length; i += 3 )
	{
		double Nudged( float by ) { var w = p.ToArray(); w[i] += by; return Loss( w ); }
		var slope = (Nudged( 0.01f ) - Nudged( -0.01f )) / 0.02;
		if ( Math.Abs( slope ) < 2e-3 ) continue;
		total++; if ( Math.Sign( slope ) == -Math.Sign( after[i] - p[i] ) ) right++;
	}
	Check( "learning goes downhill on every weight", right == total && total > 200, $"{right} of {total}" );
	Check( "and nobody who's thinking with the old network notices", bystander.Think().SequenceEqual( before ) && net.GetParameters().SequenceEqual( p ) && !trainer.Pupil.Think().SequenceEqual( before ), "it's exactly as it was, and the pupil has changed" );

	// Learning from four examples at once has to change the weights just as learning from them one by one does
	int[] groups = [4, 7]; var (a, b) = (new NetTrainer( net ), new NetTrainer( net ));
	for ( var round = 0; round < 5; round++ )
	{
		for ( var s = 0; s < 4; s++ ) { Some( sizes[0], 30 ).CopyTo( b.Pupils[s].Input, 0 ); b.Pupils[s].Input.CopyTo( a.Pupil.Input, 0 ); a.Pupil.Think(); a.LearnChoices( groups, [(byte)s, (byte)(s + round % 3)] ); }
		Thinker.ThinkTogether( b.Pupils ); for ( var s = 0; s < 4; s++ ) b.Judge( s, groups, [(byte)s, (byte)(s + round % 3)] );
		b.Blame( 4 ); a.Step(); b.Step();
	}
	var most = Apart( a.Net.GetParameters(), b.Net.GetParameters() );
	Check( "learning from four at once is the same as one by one", most < 1e-4, $"largest difference {most:0.0e+0} after five steps of about 2e-3" );
}

// Can it pick up a habit from a few examples, then change its mind?
{
	var live = new LiveClassifier( new NeuralNet( [12, 32, 8], 9 ) ) { Rate = 0.01f }; var chances = new float[8];
	float[] In( int room, float noise ) => Enumerable.Range( 0, 12 ).Select( i => i < 4 ? i == room ? 1f : 0f : random.NextSingle() * noise ).ToArray();
	float Teach( int[] habit, int examples )
	{
		for ( var e = 0; e < examples; e++ ) { var room = random.Next( 4 ); live.Remember( In( room, 0.3f ), habit[room] ); live.Practise( 4 ); }
		return Enumerable.Range( 0, 4 ).Average( room => { live.Predict( In( room, 0f ), chances ); return chances[habit[room]]; } );
	}
	var (first, second) = (Teach( [3, 1, 7, 0], 20 ), Teach( [5, 1, 2, 6], 25 ));
	Check( "learns a habit from 20 examples, and changes its mind after 25 more", first > 0.7f && second > 0.6f, $"{first:P0} and then {second:P0} sure" );

	// Someone who usually goes left when it's dark, and one time in five stops to look about
	var copycat = new LiveImitator( 3, [3, 2], 24 ); var did = new byte[2];
	for ( var i = 0; i < 1500; i++ )
	{
		var dark = random.Next( 2 );
		copycat.Watch( [dark, random.NextSingle(), 1f], [(byte)(dark == 0 ? 1 : random.NextSingle() < 0.8f ? 0 : 2), (byte)(random.NextSingle() < 0.2f ? 1 : 0)] ); copycat.Practise();
	}
	int lefts = 0, looks = 0;
	for ( var i = 0; i < 4000; i++ ) { copycat.Imitate( [1f, random.NextSingle(), 1f], did ); if ( did[0] == 0 ) lefts++; looks += did[1]; }
	Check( "imitates someone, quirks and all", Math.Abs( lefts / 4000.0 - 0.8 ) < 0.08 && Math.Abs( looks / 4000.0 - 0.2 ) < 0.07, $"goes left {lefts / 40.0:0}% (they do 80%), looks about {looks / 40.0:0}% (they do 20%)" );
}

// The trainer's network against the game's own, alone and together, and its gradients against measured slopes. It's over nine steps for
// four players, with rounds ending in the middle
(double Apart, double Wrong, double Measured) Compare( Plan plan, int nudges )
{
	const int players = 4, steps = 9, count = players * steps;
	var fast = new Network( new NeuralNet( Plan.From( $"{plan}", "" ), new Random( 6 ), last: 1f ) ); var tape = new Network.Tape( fast, count ); var all = plan.Remembers;
	Some( tape.Input.Length ).CopyTo( tape.Input, 0 );
	var (start, fresh) = (Some( players * all ), Enumerable.Range( 0, count ).Select( _ => random.Next( 6 ) == 0 ).ToArray());
	float[] Run() => fast.Forward( tape, players, steps, start, fresh );
	var output = Run().ToArray(); var apart = 0.0;
	foreach ( var some in new[] { 1, 2, 3, 4 } )
	{
		var plain = new NeuralNet( plan, fast.Parameters ); var they = Enumerable.Range( 0, some ).Select( who => { var t = new Thinker( plain ); Array.Copy( start, who * all, t.Remembered, 0, all ); return t; } ).ToArray();
		for ( var n = 0; n < count; n += players )
		{
			for ( var who = 0; who < some; who++ ) { if ( fresh[n + who] ) they[who] = new Thinker( plain ); Array.Copy( tape.Input, (n + who) * plan.Seen.Length, they[who].Input, 0, plan.Seen.Length ); }
			Thinker.ThinkTogether( they );
			for ( var who = 0; who < some; who++ ) apart = Math.Max( apart, Apart( output.AsSpan( (n + who) * plan.Out.Length, plan.Out.Length ).ToArray(), they[who].Output ) );
		}
	}

	var want = Some( output.Length );
	double Loss() { fast.Changed(); return Run().Zip( want, ( x, y ) => 0.5 * (x - (double)y) * (x - (double)y) ).Sum(); }
	for ( var i = 0; i < want.Length; i++ ) tape.OutputError[i] = output[i] - want[i];
	fast.Backward( tape, players, steps, fresh ); double wrong = 0, total = 0; var measured = 0;
	for ( var c = 0; c < nudges; c++ )
	{
		var i = random.Next( fast.Parameters.Length ); var was = fast.Parameters[i];
		double Nudged( float by ) { fast.Parameters[i] = was + by; return Loss(); }
		double Slope( float by ) => (Nudged( by ) - Nudged( -by )) / (2.0 * by);
		var (slope, closer) = (Slope( 0.004f ), Slope( 0.002f )); fast.Parameters[i] = was;
		if ( Math.Abs( slope - closer ) > 0.02 * Math.Abs( slope ) + 1e-3 ) continue; // It bends too sharply there to be measured
		measured++;
		wrong += (slope - tape.Gradient[i]) * (slope - tape.Gradient[i]); total += slope * slope;
	}
	return (apart, Math.Sqrt( wrong / (total + 1e-3) ), measured / (double)nudges);
}
foreach ( var (name, plan) in new[] { ("nothing", Plan.Usual( sizes )), ("a memory", Plan.Usual( sizes, 8 )), ("notes", Plan.Usual( sizes, 0, 3 )), ("a memory and notes", Plan.Usual( sizes, 8, 2 )), ("the last few moments, and a bit of everything", Everything()) } )
{
	var (apart, wrong, _) = Compare( plan, 900 );
	Check( $"remembering {name}, the trainer's network matches the game's and its gradients are right", apart < 1e-5 && wrong < 0.005, $"largest difference {apart:0.0e+0}, gradients {wrong:P3} off" );
}
{
	// The same for plans that nobody would think of, where things are used twice, in part, out of order, and by each other
	var all = Enumerable.Range( 0, 400 ).Select( n => (Plan: Anything( new Random( n ) ), n) ).Select( x => (x.Plan, x.n, Off: Compare( x.Plan, 40 )) ).ToArray(); var bad = all.Where( x => x.Off.Apart > 1e-3 || x.Off.Wrong > 0.05 ).ToArray();
	Check( "and so they are for any plan at all", bad.Length == 0, bad.Length == 0 ? $"{all.Length} made up by chance, off by {all.Max( x => x.Off.Apart ):0.0e+0} and {all.Max( x => x.Off.Wrong ):P1} at most, with {all.Average( x => x.Off.Measured ):P0} of the slopes measured" : $"{bad.Length} are wrong, such as number {bad[0].n}, by {bad[0].Off}: {bad[0].Plan}" );
}

{
	var powers = Enumerable.Range( 0, 12000 ).Select( i => i * 0.0137f - 86f ).ToArray(); var e = powers.ToArray(); Rows.Change<Exp>( e );
	var off = powers.Zip( e, ( x, y ) => Math.Abs( y / Math.Exp( x ) - 1 ) ).Max();
	Check( "the trainer's own exp is right", off < 5e-7, $"within {off:0.0e+0} of it" );
	var kind = new Kind { Sees = [3], Decides = [2, 2], Memory = 4 };
	Fragment Lived( float size ) { var f = new Fragment( kind ) { Version = 7 }; for ( ; f.Steps < 5; f.Steps++ ) { f.See( Some( 3 ).Select( x => x * size ).ToArray() ); f.Rewards[f.Steps] = f.Steps; f.Choices[f.Steps * 2] = 1; } return f; }
	Check( "what players did gets to the trainer whole", new[] { 1f, 5000f }.All( size =>
	{
		var (sent, got, parcel) = (Lived( size ), new Fragment( kind ), new Parcel()); sent.Pass( parcel, kind ); var bytes = parcel.Seal(); got.Pass( new Parcel( bytes, bytes.Length ), kind );
		return Parcel.IsWhole( bytes, bytes.Length ) && got.Steps == 5 && got.Version == 7 && Apart( got.Seen, sent.Seen ) <= (size < 1000f ? 1 / 2048f : 0f) && got.Rewards.SequenceEqual( sent.Rewards ) && got.Choices.SequenceEqual( sent.Choices );
	} ), "small senses and big ones" );
}

{
	// A network says so if it's given to somebody who sees or decides something else, even if there are as many numbers as before
	Parts sees = [("me", 2), ("coin", 2), ("guard", 1)], decides = [("move", 5), ("jump", 2)];
	var known = NeuralNet.Load( new NeuralNet( [5, 8, 7], 1 ).Taught( sees, decides, rules: "2" ).Save( new Label() ) );
	var same = Said( () => known.For( [("me", 2), ("coin", 2), ("guard", 1)], decides ).For( [5], [5, 2], "2" ) );
	var (rules, swapped, changed, other) = (Said( () => known.For( sees, decides, "3" ) ), Said( () => known.For( [("coin", 2), ("me", 2), ("guard", 1)], decides ) ), Said( () => known.For( [("me", 3), ("coin", 2), ("door", 1)], decides ) ), Said( () => known.For( sees, [("move", 7)] ) ));
	Check( "a network knows what it was taught", same == "nothing" && rules.Contains( "they were 2, and now they're 3" ) && swapped.Contains( "same order" ) && changed.Contains( "guard is gone, door is new, me was 2 and is 3" ) && other.Contains( "decides" ), changed );

	// Training that's kept goes back where it came from, and won't go anywhere else
	Kind Somebody( string name = "me", int memory = 8 ) => new() { Sees = [(name, 4)], Decides = [3, 2], Hidden = [16, 16], Memory = memory };
	var (first, second) = (new Ppo( Somebody(), 1 ), new Ppo( Somebody(), 2 )); var kept = first.Keep();
	string Into( Ppo ppo ) => Said( () => ppo.Resume( kept ) );
	bool Alike( byte[] a, byte[] b ) => Package.Open( a ).Pieces is var x && Package.Open( b ).Pieces is var y && x.Count == y.Count && x.All( k => k.Value.All.Cast<object>().SequenceEqual( y[k.Key].All.Cast<object>() ) );
	var fits = !Alike( kept, second.Keep() ) && Into( second ) == "nothing" && Alike( kept, second.Keep() ); var (seesElse, thinksElse) = (Into( new Ppo( Somebody( "you" ), 3 ) ), Into( new Ppo( Somebody( memory: 4 ), 3 ) ));
	Check( "training that's kept comes back whole, and only for the same player", fits && seesElse.Contains( "me is gone, you is new" ) && thinksElse.Contains( "a memory of 8" ), thinksElse );
}
{
	// A package says everything about what's in it, and anything that's happened to it since is found out
	Parts sees = [("me", 2), ("the other's coin", 3)], decides = [("move", 5), ("jump", 2)];
	NeuralNet Made( int seed, Parts sees ) => new NeuralNet( [5, 8, 7], seed, memory: 4 ).Taught( sees, decides, "2" ).Taking( [1f, 2f, 3f, 4f, 5f], [1f, 1f, 2f, 1f, 1f] );
	var it = Made( 1, sees );
	var label = new Label { Name = "Zoë \"1\", s&brain's", Major = 3, Minor = 14, Parent = "abc", About = "Practised for an hour", Taught = { ["decisions"] = "120" }, Results = { ["beats people"] = 0.8125 } };
	var file = it.Save( label ); var read = Label.Read( new MemoryStream( file ) );
	Check( "a package says everything about itself", $"{read}" == $"{label}" && read.Name == label.Name && read.Version == "3.14" && read.Id == it.Id && read.Results["beats people"] == 0.8125 && read.Rules == "2", $"{read}".Split( '\n' )[0] );

	// Whatever it's called and however finely it's kept, it's the same one. Any change to it and it isn't
	var nudged = it.GetParameters(); nudged[60] += 0.01f; Parts renamed = [("me", 2), ("their coin", 3)];
	var same = new[] { NeuralNet.Load( file ), NeuralNet.Load( it.Save( new Label { Name = "Somebody" }, exact: true ) ), Made( 1, sees ) }.All( n => n.Id == it.Id );
	var others = new[] { Made( 2, sees ), Made( 1, renamed ), it.Taking( null, null ), new NeuralNet( [5, 8, 7], nudged, 4 ).Taught( sees, decides, "2" ).Taking( it.Middle, it.Spread ) }.Select( n => n.Id ).Append( it.Id ).Distinct().Count();
	Check( "the same network always has the same id, and any change gives another", same && others == 5 && it.Id.Length == 12, it.Id );

	byte[] With( int at, byte what ) { var copy = file.ToArray(); copy[at] ^= what; return copy; }
	var said = new[] { file[..^10], file[..100], file[..5], With( file.Length - 9, 1 ), With( 12, 1 ), new byte[5000], [.. BitConverter.GetBytes( 8L ), .. "{\"a\":1}"u8] }.Select( f => Said( () => NeuralNet.Load( f ) ) ).ToArray();
	Check( "a package that's been damaged or cut short, or isn't one, is found out", said[0].Contains( "only part of it is here" ) && said[1].Contains( "Only the start" ) && said[2].Contains( "isn't a network's package" ) && said[3].Contains( "changed or damaged" ) && said.All( x => x != "nothing" ), said[3] );
}
{
	// Each time it's packaged it's the next version, even if training was put away in between, and it knows who it came from
	var path = Path.Combine( Directory.CreateTempSubdirectory().FullName, "Walker.safetensors" ); var kind = new Kind { Sees = Corridor.Player.Sees, Decides = Corridor.Player.Decides, Hidden = [16], Rules = "1" };
	void Practise( Ppo ppo ) => ppo.Run( i => new Corridor( i ), new PpoSettings { Seconds = 0.2, Workers = 2, Worlds = 16 }, null );
	Label Saved( Ppo ppo ) => ppo.Save( path, "Walker" );
	var ppo = new Ppo( kind, 7 ); Practise( ppo ); var first = Saved( ppo ); var again = Saved( ppo ); Practise( ppo ); var second = Saved( ppo );
	var later = new Ppo( kind, 8 ); later.Resume( ppo.Keep() ); Practise( later ); var third = Saved( later );
	kind.Rules = "2"; var changed = new Ppo( kind, 9 ); Practise( changed ); var fourth = Saved( changed );
	var chain = new[] { first, again, second, third, fourth }.Select( l => l.Version );
	Check( "every version follows on from the last", string.Join( " ", chain ) == "1.0 1.0 1.1 1.2 2.0" && first.Parent == "" && second.Parent == first.Id && third.Parent == second.Id && fourth.Parent == "" && long.Parse( third.Taught["decisions"] ) > long.Parse( second.Taught["decisions"] ) && $"{Label.Read( File.OpenRead( path ) )}" == $"{fourth}" && later.Decisions > ppo.Decisions, string.Join( ", ", chain ) );
	File.WriteAllText( path, "something else altogether" ); var fifth = Saved( changed );
	Check( "and saving never fails because of what was there", fifth.Id == fourth.Id && Label.Read( File.OpenRead( path ) ).Id == fifth.Id, fifth.Version );
	Directory.Delete( Path.GetDirectoryName( path ), true );
}
{
	// Senses that never change, and ones that hardly do and are a long way from zero. Both once came out as varying by less than nothing
	var stuck = Some( 40 ).Select( x => x * 10f ).ToArray(); var ppo = new Ppo( new Kind { Sees = [80], Decides = [2], Hidden = [8] }, 1 );
	var lived = Enumerable.Range( 0, 64 ).Select( _ => { var f = new Fragment( ppo.Kind ); for ( ; f.Steps < 64; f.Steps++ ) { f.See( [.. stuck, .. Some( 40 ).Select( ( x, i ) => 900f + i + x )] ); f.LogChances[f.Steps] = -0.69f; f.Rewards[f.Steps] = random.NextSingle(); } return f; } ).ToArray();
	ppo.Study( lived, new PpoSettings { BatchSize = 1024, Workers = 4 }, 0f );
	var (middle, spread) = ppo.InputScale;
	Check( "senses that never change, or hardly do, are measured right", Apart( middle[..40], stuck ) < 0.01 && spread[..40].All( x => x < 0.02f ) && spread[40..].All( x => x is > 0.5f and < 0.65f ) && ppo.ForGame().GetParameters().All( float.IsFinite ), $"spreads of {spread[..40].Max():0.000} at most, and {spread[40..].Min():0.00} to {spread[40..].Max():0.00} (it's really 0.58)" );
}

{
	// Forgetting in the middle of a round. If nobody cares about the future, it comes to the same as the round ending, and that's the
	// same as somebody else carrying on from there. Decisions are gone over 32 at a time, and it mustn't matter whether it happens between two lots
	var kind = new Kind { Sees = [5], Decides = [3], Hidden = [16], Memory = 8, Notes = 2 }; var see = Some( 16 * 64 * 5 ); var luck = Some( 16 * 64 );
	float[] Taught( int at, bool ended, bool forgot, bool apart = false )
	{
		var ppo = new Ppo( kind, 5 ); float[] found = null; ppo.Peek = all => found ??= all.SelectMany( x => x ).ToArray();
		Fragment Lived( int who, int from, int to )
		{
			var f = new Fragment( ppo.Kind );
			for ( var i = from; i < to; i++, f.Steps++ )
			{
				f.See( see.AsSpan( (who * 64 + i) * 5, 5 ) );
				(f.Choices[f.Steps], f.LogChances[f.Steps], f.Rewards[f.Steps]) = ((byte)((who + i) % 3), -1.1f, luck[who * 64 + i]);
				if ( i == at - 1 && !apart ) (f.Ended[f.Steps], f.Forgot[f.Steps]) = ((byte)(ended ? 1 : 0), (byte)(forgot ? 1 : 0));
			}
			return f;
		}
		var lived = Enumerable.Range( 0, 16 ).SelectMany( who => apart ? new[] { Lived( who, 0, at ), Lived( who, at, 64 ) } : [Lived( who, 0, 64 )] ).ToArray();
		ppo.Study( lived, new PpoSettings { BatchSize = 1024, Workers = 2, Epochs = 1, Patience = 0f }, 0f );
		return found;
	}
	var (inside, between) = (Apart( Taught( 20, true, false ), Taught( 20, false, true ) ), Apart( Taught( 32, true, false ), Taught( 32, false, true ) ));
	var (split, matters) = (Apart( Taught( 32, false, true ), Taught( 32, false, false, apart: true ) ), new[] { 20, 32 }.Min( at => Apart( Taught( at, false, true ), Taught( at, false, false ) ) ));
	Check( "the trainer knows when somebody has forgotten everything", inside < 1e-5 && between < 1e-5 && split < 1e-5 && matters > 1e-4, $"off by {inside:0.0e+0} in the middle of a stretch and {Math.Max( between, split ):0.0e+0} between two, and it would be {matters:0.0e+0} if it didn't" );
}

string noCard = null; try { Gpu.Find().Dispose(); } catch ( PlatformNotSupportedException e ) { noCard = $"not checked. {e.Message}"; }
{
	// The graphics card against the processor, when they learn from the same decisions. It usually works in 16 bits, and in 32 it should come to the same.
	// Only one thread helps, because what threads add up between them depends a little on who does what
	float[][] Taught( Plan plan, bool graphics, bool exact, bool saturate = false )
	{
		Environment.SetEnvironmentVariable( "SANDBRAIN_EXACT", exact ? "1" : "0" ); var luck = new Random( 3 ); float[] Any( int count ) => Enumerable.Range( 0, count ).Select( _ => luck.NextSingle() * 2f - 1f ).ToArray();
		var ppo = new Ppo( new Kind { Sees = [plan.Seen.Length], Decides = [plan.Out.Length - 2, 2], Plan = plan }, 5 ); float[][] found = null; ppo.Peek = all => found ??= all;
		if ( saturate )
		{
			var layer = plan.Layers[0];
			int bias = layer.From * layer.To;
			ppo.policy.Parameters[bias] = -128;
			ppo.policy.Parameters[bias + 1] = 128;
		}
		var lived = Enumerable.Range( 0, 9 ).Select( who =>
		{
			var f = new Fragment( ppo.Kind ); Any( f.Remembered.Length ).CopyTo( f.Remembered, 0 );
			for ( ; f.Steps < 64 - who * 3; f.Steps++ )
			{
				f.See( Any( plan.Seen.Length ) ); (f.Choices[f.Steps * 2], f.Choices[f.Steps * 2 + 1]) = ((byte)luck.Next( plan.Out.Length - 2 ), (byte)luck.Next( 2 ));
				(f.LogChances[f.Steps], f.Rewards[f.Steps], f.Ended[f.Steps], f.Forgot[f.Steps]) = (-2f, luck.NextSingle(), (byte)(luck.Next( 20 ) == 0 ? 1 : 0), (byte)(luck.Next( 20 ) == 0 ? 1 : 0));
			}
			return f;
		} ).ToArray();
		ppo.Study( lived, new PpoSettings { BatchSize = 4096, Workers = 1, Epochs = 1, Graphics = graphics }, 0f ); ppo.Dismiss(); Environment.SetEnvironmentVariable( "SANDBRAIN_EXACT", null );
		return [.. found, .. ppo.policy.Pieces( "" ).Concat( ppo.value.Pieces( "" ) ).Select( x => x.Item2 ).OfType<float[]>(), [(float)ppo.ValueLoss, (float)ppo.Foreseen], [(float)ppo.Moved]];
	}
	double Off( float[][] a, float[][] b ) => a.Zip( b, ( x, y ) => Math.Sqrt( x.Zip( y, ( p, q ) => (p - (double)q) * (p - q) ).Sum() / y.Sum( q => q * (double)q ) ) ).Max();
	if ( noCard is null )
	{
		// The gate is only used inside a product, so backward must recompute it.
		// Its first two outputs should saturate without spoiling the other gradients.
		double error = 0;
		foreach ( int width in new[] { 7, 16 } )
		{
			var gates = new Plan( 8, "saturated gates" );
			var x = gates.Layer( gates.Seen, width );
			gates.Layer( gates.Times( gates.Sigmoid( x ), gates.Tanh( x ) ), 6 );
			var cpu = Taught( gates, false, false, true )[0];
			foreach ( bool exact in new[] { true, false } )
			{
				var card = Taught( gates, true, exact, true )[0];
				if ( !card.All( float.IsFinite ) || !card.Take( width * 9 ).Any( g => g != 0 ) ) error = double.PositiveInfinity;
				else error = Math.Max( error, Apart( cpu, card ) );
			}
		}
		Check( "recomputed saturated sigmoids keep gradients finite", error < 0.002, $"maximum gradient difference {error:G3}" );
	}
	Plan[] plans = noCard is null ? [Plan.Usual( [7, 6] ), Temporal.Clocked( 15, [32, 16], 8, 8, 6 ), Temporal.Clocked( 15, [32, 16], 8, 8, 6, true ), Temporal.Feedback( 16, 32, 16, 8, 6 ), Plastic.Programmed( 16, 32, 16, 8, 6 ), Plastic.Programmed( 16, 32, 16, 8, 6, 0f, true ), Attention.Read( 7, 4, 12, 16, 8, 6, 4 ), Temporal.Adaptive( 16, [32, 16], 8, 8, 6 ), Temporal.Adaptive( 16, [32, 16], 8, 8, 6, true ), Plan.Usual( sizes ), Plan.Usual( sizes, 8 ), Plan.Usual( sizes, 70, 2 ), Plan.Usual( [50, 48, 32, 6], 16 ), Plan.Usual( [90, 160, 80, 9], 48 ), Everything(), .. Enumerable.Range( 0, 12 ).Select( n => Anything( new Random( n ) ) )] : [];
	var off = plans.Select( p => { var right = Taught( p, false, false ); return (Exact: Off( Taught( p, true, true ), right ), Quick: Off( Taught( p, true, false ), right )); } ).DefaultIfEmpty().ToArray();
	Check( "the graphics card teaches just what the processor does", off.All( x => x.Exact < 1e-4 && x.Quick < 0.05 ), noCard ?? $"{plans.Length} kinds of network, off by {off.Max( x => x.Exact ):0.0e+0} at most in 32 bits, and in 16 by {off.Average( x => x.Quick ):0.0e+0} usually and {off.Max( x => x.Quick ):0.0e+0} at most" );
}

if ( noCard is null )
{
	// A game that's on the card too. The processor goes through the very same decisions, from what they remembered half way, and it should all come to the same
	var ppo = new Ppo( new Kind { Sees = [Dials.Seen], Decides = [3, 2], Hidden = [16], Memory = 8, Notes = 1 }, 5 ) { Stretch = 16 }; const int steps = 32, each = steps + 1, players = Dials.Many; var remembers = ppo.Kind.Remembers;
	using var card = ppo.OnCard( players ); var world = new Dials( card.Card ); T[] Got<T>( Gpu.Memory m ) where T : unmanaged => card.Card.Fetch<T>( m );
	card.Practise( world, steps, 0.9f ); var before = Got<float>( card.remembered )[..(players * remembers)]; var (average, deviation, reward) = card.Practise( world, steps, 0.9f );
	var all = new Experience { Players = players, Rows = players * each, Stretches = players * 2, Remembered = before, Seen = Got<float>( card.seen ), Fresh = Got<bool>( card.fresh ), Choices = Got<byte>( card.choices ), LogChances = Got<float>( card.logChances ), Advantages = Got<float>( card.advantages ), Returns = Got<float>( card.returns ), Values = new float[players * each],
		Starts = [.. Enumerable.Range( 0, players ).Select( who => who * each )], Steps = [.. Enumerable.Repeat( steps, players )], FirstStretch = [.. Enumerable.Range( 0, players ).Select( who => who * 2 )] };
	var twin = new Ppo( ppo.Kind, 5 ) { Stretch = 16 }; using var crew = new Crew( 1 ); var plain = new Processor( twin, crew, twin.policy, twin.value ); plain.Begin( all );
	var (astray, got, options) = (Apart( all.Values, Got<float>( card.values )[..all.Values.Length] ), 0.0, 0.0);
	for ( var who = 0; who < players; who++ )
		for ( var (t, next, running) = (steps - 1, all.Values[who * each + steps], 0f); t >= 0; t-- )
		{
			var (row, look) = (who * each + t, steps + t); var r = all.Choices[row * 2] - all.Choices[row * 2 + 1] * 0.5f + who % 3; if ( (look + 1 + who) % 5 == 0 ) next = running = 0f;
			running = r + 0.9f * next - all.Values[row] + 0.9f * 0.95f * running; next = all.Values[row]; got += r; options += Math.Exp( -all.LogChances[row] );
			astray = new[] { astray, Math.Abs( running - all.Advantages[row] ), Math.Abs( running + next - all.Returns[row] ), all.Fresh[row] == ((look + who) % 5 == 0) ? 0 : 1, Enumerable.Range( 0, Dials.Seen ).Max( n => Math.Abs( all.Seen[row * Dials.Seen + n] - Dials.At( n, who, look ) ) ) }.Max();
		}
	var pieces = Enumerable.Range( 0, players * 2 ).Select( n => new Piece( n / 2 * each + n % 2 * 16, 16, n ) ).ToArray(); float[][] a = null, b = null; (ppo.Peek, twin.Peek) = (x => a = x, x => b = x);
	foreach ( var maths in new Maths[] { card, plain } ) maths.Learn( pieces, new Aim( average, deviation, 0.01f, 0.001f ) );
	var (off, moved) = (a.Zip( b, Apart ).Max(), card.Finish().Moved); (options, got) = (options / (players * steps), got / (players * steps));
	Check( "a game that's on the card as well is practised right", astray < 0.02 && off < 0.02 && Math.Abs( moved ) < 1e-4 && Math.Abs( options - 6 ) < 0.2 && Math.Abs( got - reward ) < 1e-4, $"{players} players, off by {astray:0.0e+0} in what they did and {off:0.0e+0} in what they learn from it, and they chose as if there were {options:0.00} options of 6" );
}

StudyChecks.Run( Check, noCard is null );

// Learning whole games
double Won( NeuralNet player, Func<int, IWorld> make, int rounds = 300 ) => Enumerable.Range( 0, rounds ).Count( r => make( 9000 + r ).Play( player, random, 0f )[0] > 0.5f ) / (double)rounds;
{
	// Walk along a corridor to the end that's lit, and press the button of the matching colour there
	var ppo = new Ppo( Corridor.Player, 1 ); var last = 0.0;
	ppo.Run( i => new Corridor( i ), new PpoSettings { Seconds = 6, ReportEvery = 1, Rate = 0.002f, Patience = 0.97f }, x => last = x.AverageReward );
	var won = Won( ppo.ForGame(), i => new Corridor( i ) );
	Check( "the trainer solves a small game, and what it learned works in the game's own network code", last > 0.9 && won > 0.97, $"average score {last:0.00} of about 0.95, won {won:P0}" );

	// The same with numbers of awkward sizes. The scale should be worked out, and still be right for the game
	var awkward = new Ppo( Corridor.Player, 2 );
	awkward.Run( i => new Corridor( i, awkward: true ), new PpoSettings { Seconds = 6, Rate = 0.002f, Patience = 0.97f, Rescale = true }, null );
	won = Won( awkward.ForGame(), i => new Corridor( i, awkward: true ) );
	Check( "learns whatever size the numbers are", won > 0.95, $"won {won:P0}" );
}
{
	// Worlds where nothing happens at first, and too few of them for a whole batch. Afterwards the threads should have gone home
	var ppo = new Ppo( new Kind { Sees = [4], Decides = [3, 2], Hidden = [32, 32], Memory = 8 }, 1 ); var was = ppo.ForGame().GetParameters();
	ppo.Run( i => new Corridor( i, wait: i < 12 ? 40 : 0 ), new PpoSettings { Seconds = 1, Workers = 4, Worlds = 12 }, null );
	var busy = Process.GetCurrentProcess().TotalProcessorTime; System.Threading.Thread.Sleep( 500 ); var idle = (Process.GetCurrentProcess().TotalProcessorTime - busy).TotalSeconds / 0.5;
	Check( "it learns from a slow start and a handful of worlds, and stops working when it's done", !was.SequenceEqual( ppo.ForGame().GetParameters() ) && ppo.InputScale.Spread.All( s => s == 1f ) && idle < 0.3, $"{idle:0.00} cores busy afterwards" );
}
{
	// Three players who take turns, so two are always sitting out. The world checks that it's only told what was chosen by whoever was asked,
	// and what each of them got has to reach the trainer, even if it was somebody else's turn when it happened
	var ppo = new Ppo( new Kind { Sees = [3], Decides = [2], Hidden = [16] }, 1 ); var (built, told) = (0, 0.0);
	ppo.Run( i => { System.Threading.Interlocked.Increment( ref built ); return new Turns( i ); }, new PpoSettings { Seconds = 1, Workers = 4, Worlds = 64, ReportEvery = 0.5 }, x => told = x.AverageReward );
	var got = new Turns( 1 ).Play( ppo.ForGame(), random );
	Check( "players can sit out, and still find out how it went", Turns.Wrong == 0 && Math.Abs( told - 2.0 / 3 ) < 0.02 && got.Sum() == 2f && built > 1000, $"{built:N0} worlds, nobody was ever asked at the wrong time, and they got {told:0.00} a round of 0.67" );
	string Broken( Action<Place> show ) { try { new Ppo( new Kind { Sees = [("turn", 3)], Decides = [2] }, 1 ).Run( _ => new Odd( show ), new PpoSettings { Worlds = 1, Workers = 1, Seconds = 0.1 }, null ); return "nothing"; } catch ( InvalidOperationException e ) { return e.Message; } }
	var (few, many) = (Broken( p => p.See( 1f, 2f ) ), Broken( p => p.See( 1f, 2f, 3f, 4f ) ));
	Check( "a world that shows them the wrong amount is found out", few.Contains( "(turn 3), and this world only shows them 2" ) && many.Contains( "gives them more" ), few );
}
{
	// A colour is shown once, and asked for later. Only somebody who remembers can do better than half right
	double Right( int memory, int notes, bool graphics = false )
	{
		var ppo = new Ppo( new Kind { Sees = [3], Decides = [2], Hidden = [32], Memory = memory, Notes = notes }, 3 );
		ppo.Run( i => new Riddle( i ), new PpoSettings { Seconds = 6, Rate = 0.003f, Patience = 0.95f, BatchSize = 1024, Horizon = 64, Workers = 4, Graphics = graphics }, null );
		return Won( ppo.ForGame(), i => new Riddle( i ) );
	}
	var (none, memory, notes) = (Right( 0, 0 ), Right( 16, 0 ), Right( 0, 2 ));
	Check( "a memory or notes let it use what it saw earlier", none < 0.6 && memory > 0.95 && notes > 0.95, $"{memory:P0} and {notes:P0} right, against {none:P0} without either" );
	var card = noCard is null ? Right( 16, 1, graphics: true ) : 1.0;
	Check( "and so they do if they think and learn on the graphics card", card > 0.95, noCard ?? $"{card:P0} right" );
}

Console.WriteLine( failed ? "Something is broken." : "All good." );
return failed ? 1 : 0;

/// <summary>Every kind of step there is: blocks that add to what's there, round the same loop three times, and looking back over the last five moments.</summary>
static Plan Everything()
{
	var p = new Plan( 50, "a bit of everything" );
	var x = p.Layer( p.Seen, 18 ); Block? loop = null;
	for ( var turn = 0; turn < 3; turn++ ) { var made = p.Layer( p.Norm( x ), 18, like: loop ); loop ??= made; x = p.Add( x, p.Tanh( made ), 0.7f ); }
	var past = p.Recall( 5 * 18 ); var recent = p.Join( past[18..], x ); p.Remember( past, recent );
	var chances = p.Softmax( p.Multiply( recent, p.Layer( x, 18 ), 5 ) ); var found = p.Multiply( chances, recent, 1 );
	var mood = p.Recall( 6 ); var gate = p.Sigmoid( p.Layer( [found, mood], 7 ) ); var next = p.Blend( mood, p.Tanh( p.Layer( [mood, x], 6 ) ), gate[..6] ); p.Remember( mood, next );
	var table = p.Multiply( x, p.Unit( found ), 6 );
	p.Layer( p.Join( p.Times( x, p.Tanh( found ) ), p.Times( found, gate[6..] ), p.Blend( next, mood, gate[6..] ), table ), 11 );
	return p;
}

/// <summary>Some steps at random, each working from any of what's there already. What's remembered is squashed, so that nothing grows without end.</summary>
static Plan Anything( Random random )
{
	var p = new Plan( random.Next( 4, 9 ), "anything" ); var all = new List<Block> { p.Seen, p.Recall( 5 ), p.Recall( 4 ) }; var (first, second) = (all[1], all[2]);
	Block Any() { var x = all[random.Next( Math.Max( 0, all.Count - 7 ), all.Count )]; return x.Length > 4 && random.Next( 3 ) == 0 ? x.Slice( random.Next( x.Length - 3 ), 4 ) : x; }
	Block Four() => Any() is var x && x.Length > 4 ? x.Slice( random.Next( x.Length - 3 ), 4 ) : x; Block Folded( Block x ) => p.Add( x[..2], x[2..] ); Block? like = null;
	for ( var n = random.Next( 3, 14 ); n > 0; n-- )
		all.Add( random.Next( 13 ) switch
		{
			0 => p.Layer( Any(), random.Next( 4, 9 ) ), 1 => p.Layer( [Any(), Any()], 6 ), 2 => (like = p.Layer( Four(), 4, like )).Value, 3 or 4 => p.Tanh( Any() ), 5 => p.Sigmoid( Any() ), 6 => p.Add( Four(), Four(), -0.7f ), 7 => p.Times( Four(), random.Next( 2 ) == 0 ? Four() : Four()[..1] ),
			8 => p.Blend( Four(), Four(), random.Next( 2 ) == 0 ? Four() : Four()[1..2] ), 9 => p.Norm( p.Join( Any(), p.Seen ) ), 10 => p.Softmax( Any() ), 11 => p.Join( Any(), Folded( Four() ), Any() ), _ => p.Join( p.Multiply( Four(), Four(), 2 ), p.Unit( p.Join( Four(), p.Seen ) ) )
		} );
	var (a, b) = (random.Next( 3 ) == 0 ? second : p.Tanh( Four() ), random.Next( 3 ) == 0 ? first[..4] : p.Tanh( Four() ));
	if ( random.Next( 2 ) == 0 ) { p.Remember( second, b ); p.Remember( first, p.Join( a, p.Tanh( Four()[..1] ) ) ); } else { p.Remember( first, p.Join( a, p.Tanh( Four()[..1] ) ) ); p.Remember( second, b ); }
	p.Layer( [p.Tanh( Any() ), p.Tanh( Any() )], 5 ); return p;
}

/// <summary>Players on the graphics card who watch some dials go round, and are paid by what they choose. Every so often they start afresh.</summary>
sealed class Dials : ICardWorld
{
	public ulong Enabled { get; set; }
	public const int Many = 1000, Seen = 5; readonly Gpu gpu; readonly Gpu.Memory sees, ended, chosen, rewards; int look;
	public int Players => Many; public int Apart => Many; public ulong Sees => sees.Address; public ulong Afresh => ended.Address; public ulong Ended => ended.Address; public ulong Chosen => chosen.Address; public ulong Rewards => rewards.Address;
	public static float At( int n, int p, int look ) => (n * 5 + p * 3 + look * 7) % 11 / 8f - 0.5f;
	public Dials( Gpu gpu ) { this.gpu = gpu; (sees, ended, chosen, rewards) = (gpu.Card( Many * Seen * 4 ), gpu.Card( Many * 4 ), gpu.Card( Many * 8 ), gpu.Card( Many * 4 )); var list = gpu.New(); Show( list ); list.Start(); }
	void Show( Gpu.List list ) => list.Run( gpu.Program( "show", 5, 1, k =>
	{
		var (p, now) = (k.Group( 0 ), k.Given( 4 ).As( "u32" )); Kernel.V Get( int from, Kernel.V i ) => k.Load( "f32", k.Given( from ), i );
		for ( var n = 0; n < Seen; n++ ) k.Store( k.Given( 0 ), p + (double)(n * Many), ((p * 3 + now * 7 + (double)(n * 5)) % 11).As( "f32" ) / 8 + -0.5 );
		k.Store( k.Given( 1 ), p, ((now + p) % 5).Is( 0 ).Or( k.Const( "f32", 1 ), k.Const( "f32", 0 ) ) ); k.Store( k.Given( 3 ), p, Get( 2, p ) + Get( 2, p + (double)Many ) * -0.5 + (p % 3).As( "f32" ) );
	} ), (Many, 1, 1), sees.Address, ended.Address, chosen.Address, rewards.Address, (ulong)look );
	public void Step( Gpu.List list ) { look++; Show( list ); }
}

/// <summary>One go at walking along a corridor.</summary>
sealed class Corridor : IWorld
{
	public static readonly Kind Player = new() { Sees = [("place", 1), ("light", 1), ("colour", 1), ("time", 1)], Decides = [("walk", 3), ("press", 2)], Hidden = [32, 32] };
	readonly bool awkward; readonly int lit, colour; int position, steps, wait;
	public Corridor( int seed, bool awkward = false, int wait = 0 ) { var random = new Random( seed ); (this.awkward, this.wait, position, lit, colour) = (awkward, wait, random.Next( 3, 8 ), random.Next( 2 ), random.Next( 2 )); }
	public void Step( ReadOnlySpan<Place> places )
	{
		var me = places[0];
		if ( wait-- > 0 ) return;
		if ( me.Chose is { Length: > 0 } did )
		{
			position = Math.Clamp( position + did[0] - 1, 0, 10 ); steps++;
			me.Ended = position is 0 or 10 || steps >= 20;
			me.Reward = -0.01f + (me.Ended && position == lit * 10 && did[1] == colour ? 1f : 0f);
			if ( me.Ended ) return;
		}
		if ( awkward ) me.See( position * 400f + 9000f, lit * 0.1f - 0.05f, colour * 2 - 1, steps * 15f - 700f );
		else me.See( position / 10f, lit * 2 - 1, colour * 2 - 1, steps / 20f );
	}
}

/// <summary>Shows a colour, waits up to a dozen steps, then asks which it was.</summary>
sealed class Riddle : IWorld
{
	readonly Random random; readonly int colour; int wait; bool first = true;
	public Riddle( int seed ) { random = new Random( seed ); (colour, wait) = (random.Next( 2 ), random.Next( 4, 13 )); }
	public void Step( ReadOnlySpan<Place> places )
	{
		var me = places[0];
		if ( me.Chose is { Length: > 0 } did && wait-- == 0 )
		{
			(me.Ended, me.Reward) = (true, did[0] == colour ? 1f : -1f);
			return;
		}
		me.See( first ? colour * 2 - 1 : 0f, wait == 0 ? 1f : 0f, random.NextSingle() );
		first = false;
	}
}

/// <summary>Three players take turns for seven goes. Whoever goes last loses, and the others each win.</summary>
sealed class Turns( int seed ) : IWorld
{
	public static int Wrong; int turn = seed % 3, goes;
	public int Places => 3;
	public void Step( ReadOnlySpan<Place> places )
	{
		for ( var n = 0; n < 3; n++ ) if ( places[n].Chose.Length > 0 != (goes > 0 && n == turn) ) System.Threading.Interlocked.Increment( ref Wrong );
		if ( goes++ == 7 ) for ( var n = 0; n < 3; n++ ) (places[n].Ended, places[n].Reward) = (true, n == turn ? 0f : 1f);
		else places[turn = (turn + 1) % 3].See( turn, goes, 1f );
	}
}

sealed class Odd( Action<Place> show ) : IWorld { public void Step( ReadOnlySpan<Place> places ) => show( places[0] ); }
