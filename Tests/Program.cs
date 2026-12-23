using System;
using System.Diagnostics;
using System.Linq;
using Sandbrain;

var failed = false;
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
var net = new NeuralNet( sizes, 3 );
var p = net.GetParameters().Zip( Some( net.GetParameters().Length ), ( a, b ) => a + b * 0.15f ).ToArray();
net.SetParameters( p );
var worst = Enumerable.Range( 0, 50 ).Max( _ => { var x = Some( sizes[0], 30 ); x.CopyTo( net.Input, 0 ); return Apart( Simple( p, x ), net.Think() ); } );
Check( "thinking matches a simple version", worst < 1e-5, $"largest difference {worst:0.0e+0}" );
for ( var i = 0; i < sizes[0]; i++ ) net.Input[i] = random.NextSingle() * 20000f - 10000f;
Check( "huge inputs don't overflow", net.Think().All( float.IsFinite ), "all outputs are numbers" );
var text = net.Save( out var scale );
Check( "saving and loading", Apart( p, NeuralNet.Load( sizes, scale, text ).GetParameters() ) <= scale, $"{text.Length / 1024f:0.0} KB of text, to within {scale:0.0e+0}" );

{
	// One that takes in positions in the thousands beside something that never changes has weights of very different sizes
	var (middle, spread) = (Enumerable.Range( 0, 50 ).Select( i => i < 3 ? 3000f : 0f ).ToArray(), Enumerable.Range( 0, 50 ).Select( i => i < 3 ? 20f : i == 3 ? 0.01f : 1f ).ToArray());
	var mixed = net.Copy().TakeUnscaled( middle, spread ).GiveUnscaled( [500f, 0f], [900f, 1f] ); var back = NeuralNet.Load( sizes, 0f, mixed.Save( out _ ) );
	var x = Some( 50 ).Select( ( v, i ) => i == 3 ? 0f : middle[i] + v * spread[i] ).ToArray(); x.CopyTo( mixed.Input, 0 ); x.CopyTo( back.Input, 0 );
	Check( "one that takes in things of all sizes survives being saved", Apart( mixed.Think(), back.Think() ) < 1e-6, "it comes back exactly as it was" );
}

// The learning direction, against slopes measured by nudging each weight. One Adam step moves every
// weight by about the rate, against its slope, so signs are what can be compared from outside.
{
	var x = Some( sizes[0] );
	double Loss( float[] w ) { var y = Simple( w, x ); return Math.Log( y.Sum( v => Math.Exp( v ) ) ) - y[6]; }
	var copy = net.Copy(); var trainer = new NetTrainer( copy ) { Rate = 1e-3f };
	x.CopyTo( copy.Input, 0 ); copy.Think(); trainer.LearnChoice( 0, 11, 6 ); trainer.Step();
	var after = copy.GetParameters(); int right = 0, total = 0;
	for ( var i = 0; i < p.Length; i += 3 )
	{
		double Nudged( float by ) { var w = p.ToArray(); w[i] += by; return Loss( w ); }
		var slope = (Nudged( 0.01f ) - Nudged( -0.01f )) / 0.02;
		if ( Math.Abs( slope ) < 2e-3 ) continue;
		total++; if ( Math.Sign( slope ) == -Math.Sign( after[i] - p[i] ) ) right++;
	}
	Check( "learning goes downhill on every weight", right == total && total > 200, $"{right} of {total}" );

	// Learning from four examples at once has to change the weights just as learning from them one by one does
	int[] groups = [4, 7]; var (alone, together) = (net.Copy(), net.Copy()); var (a, b) = (new NetTrainer( alone ), new NetTrainer( together ));
	for ( var round = 0; round < 5; round++ )
	{
		for ( var s = 0; s < 4; s++ ) { Some( sizes[0], 30 ).CopyTo( together.InputOf( s ), 0 ); together.InputOf( s ).CopyTo( alone.Input, 0 ); alone.Think(); a.LearnChoices( groups, [(byte)s, (byte)(s + round % 3)] ); }
		together.ThinkTogether( 4 ); for ( var s = 0; s < 4; s++ ) b.Judge( s, groups, [(byte)s, (byte)(s + round % 3)] );
		b.Blame( 4 ); a.Step(); b.Step();
	}
	var most = Apart( alone.GetParameters(), together.GetParameters() );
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
foreach ( var (name, memory, notes) in new[] { ("nothing", 0, 0), ("a memory", 8, 0), ("notes", 0, 3), ("a memory and notes", 8, 2) } )
{
	const int players = 4, steps = 9, count = players * steps;
	var rng = new Rng( 6 ); var fast = new Network( sizes, ref rng, 1f, memory, notes ); var tape = new Network.Tape( fast, count ); var all = fast.Remembers;
	Some( tape.Input.Length ).CopyTo( tape.Input, 0 );
	var (start, fresh) = (Some( players * all ), Enumerable.Range( 0, count ).Select( _ => random.Next( 6 ) == 0 ).ToArray());
	float[] Run() => fast.Forward( tape, players, steps, start, fresh );
	var output = Run().ToArray(); var apart = 0.0;
	foreach ( var some in new[] { 1, 2, 3, 4 } )
	{
		var plain = new NeuralNet( sizes, fast.Parameters, memory, notes ); var minds = Enumerable.Range( 0, players ).Select( who => start.AsSpan( who * all, all ).ToArray() ).ToArray();
		for ( var n = 0; n < count; n += players )
		{
			for ( var who = 0; who < some; who++ ) { if ( fresh[n + who] ) Array.Clear( minds[who] ); Array.Copy( tape.Input, (n + who) * sizes[0], plain.InputOf( who ), 0, sizes[0] ); }
			plain.ThinkTogether( some, minds );
			for ( var who = 0; who < some; who++ ) apart = Math.Max( apart, Apart( output.AsSpan( (n + who) * sizes[^1], sizes[^1] ).ToArray(), plain.OutputOf( who ) ) );
		}
	}

	// Part of the mistake is in what the last layer worked from, as it is when they're also learning to predict
	var (want, recall) = (Some( output.Length ), Some( tape.After.Length ));
	double Loss() { fast.Changed(); double Off( float[] a, float[] b ) => a.Zip( b, ( x, y ) => 0.5 * (x - (double)y) * (x - (double)y) ).Sum(); return Off( Run(), want ) + Off( tape.After, recall ); }
	for ( var i = 0; i < want.Length; i++ ) tape.OutputError[i] = output[i] - want[i];
	for ( var i = 0; i < recall.Length; i++ ) tape.AlsoWrong[i] = tape.After[i] - recall[i];
	fast.Backward( tape, players, steps, fresh ); double wrong = 0, total = 0;
	for ( var c = 0; c < 900; c++ )
	{
		var i = random.Next( fast.Parameters.Length ); var was = fast.Parameters[i];
		double Nudged( float by ) { fast.Parameters[i] = was + by; return Loss(); }
		var slope = (Nudged( 0.004f ) - Nudged( -0.004f )) / 0.008; fast.Parameters[i] = was;
		wrong += (slope - tape.Gradient[i]) * (slope - tape.Gradient[i]); total += slope * slope;
	}
	Check( $"remembering {name}, the trainer's network matches the game's and its gradients are right", apart < 1e-5 && Math.Sqrt( wrong / total ) < 0.005, $"largest difference {apart:0.0e+0}, gradients {Math.Sqrt( wrong / total ):P3} off" );
}

{
	var every = Enumerable.Range( 0, 65536 ).Select( i => (short)i ).Where( i => Half.IsFinite( BitConverter.Int16BitsToHalf( i ) ) ).Append( (short)1 ).ToArray(); var wide = new float[every.Length];
	Rows.Widen( every, wide );
	Check( "16-bit senses come out as they went in", every.Zip( wide, ( a, b ) => (float)BitConverter.Int16BitsToHalf( a ) == b ).All( x => x ), $"all {every.Length:N0} of them" );
	var powers = Enumerable.Range( 0, 12000 ).Select( i => i * 0.0137f - 86f ).ToArray(); var e = powers.ToArray(); Rows.Change<Exp>( e );
	var off = powers.Zip( e, ( x, y ) => Math.Abs( y / Math.Exp( x ) - 1 ) ).Max();
	Check( "the trainer's own exp is right", off < 5e-7, $"within {off:0.0e+0} of it" );
	var kind = new Kind { Inputs = 3, Choices = [2, 2], Memory = 4, Wonders = 1 };
	Fragment Lived( float size ) { var f = new Fragment( kind ) { Version = 7 }; for ( ; f.Steps < 5; f.Steps++ ) { f.See( Some( 3 ).Select( x => x * size ).ToArray() ); f.Rewards[f.Steps] = f.Steps; f.Choices[f.Steps * 2] = 1; } return f; }
	Check( "what players did gets to the trainer whole", new[] { 1f, 5000f }.All( size =>
	{
		var (sent, got, parcel) = (Lived( size ), new Fragment( kind ), new Parcel()); sent.Pass( parcel, kind ); var bytes = parcel.Seal(); got.Pass( new Parcel( bytes, bytes.Length ), kind );
		return Parcel.IsWhole( bytes, bytes.Length ) && got.Steps == 5 && got.Version == 7 && (size < 1000f ? got.Seen.AsSpan( 0, 15 ).SequenceEqual( sent.Seen.AsSpan( 0, 15 ) ) : got.Exact.AsSpan( 0, 15 ).SequenceEqual( sent.Exact.AsSpan( 0, 15 ) )) && got.Rewards.SequenceEqual( sent.Rewards ) && got.Choices.SequenceEqual( sent.Choices );
	} ), "small senses and big ones" );
}

{
	// Senses that never change, and ones that hardly do and are a long way from zero. Both once came out as varying by less than nothing
	var stuck = Some( 40 ).Select( x => x * 10f ).ToArray(); var ppo = new Ppo( 80, [2], [8], 1 );
	var lived = Enumerable.Range( 0, 64 ).Select( _ => { var f = new Fragment( ppo.Kind ); for ( ; f.Steps < 64; f.Steps++ ) { f.See( [.. stuck, .. Some( 40 ).Select( ( x, i ) => 900f + i + x )] ); f.LogChances[f.Steps] = -0.69f; f.Rewards[f.Steps] = random.NextSingle(); } return f; } ).ToArray();
	ppo.Study( lived, new PpoSettings { BatchSize = 1024, Workers = 4 }, 0f );
	var (middle, spread) = ppo.InputScale;
	Check( "senses that never change, or hardly do, are measured right", Apart( middle[..40], stuck ) < 0.01 && spread[..40].All( x => x < 0.02f ) && spread[40..].All( x => x is > 0.5f and < 0.65f ) && ppo.Policy.All( float.IsFinite ), $"spreads of {spread[..40].Max():0.000} at most, and {spread[40..].Min():0.00} to {spread[40..].Max():0.00} (it's really 0.58)" );
}

{
	// Forgetting in the middle of a round. If nobody cares about the future, it comes to the same as the round ending, and that's the
	// same as somebody else carrying on from there. Decisions are gone over 32 at a time, and it mustn't matter whether it happens between two lots
	var kind = new Kind { Inputs = 5, Choices = [3], Memory = 8, Notes = 2 }; var see = Some( 16 * 64 * 5 ); var luck = Some( 16 * 64 );
	float[] Taught( int at, bool ended, bool forgot, bool apart = false )
	{
		var ppo = new Ppo( 5, [3], [16], 5, null, 8, notes: 2 ); float[] found = null; ppo.Peek = all => found ??= all.SelectMany( x => x ).ToArray();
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
	Check( "the trainer knows when somebody has forgotten everything", inside < 1e-6 && between < 1e-6 && split < 1e-5 && matters > 1e-4, $"off by {inside:0.0e+0} in the middle of a stretch and {Math.Max( between, split ):0.0e+0} between two, and it would be {matters:0.0e+0} if it didn't" );
}

// Learning whole games
IWorld[] Many( Func<int, IWorld> make, int count = 256 ) => Enumerable.Range( 0, count ).Select( make ).ToArray();
double Won( NeuralNet player, Func<int, IWorld> make, int rounds = 300 )
{
	var (won, choices) = (0, new byte[2]);
	for ( var r = 0; r < rounds; r++ )
	{
		var (world, mind, score) = (make( 9000 + r ), new float[player.Remembers], 0f);
		do { world.Look( 0, player.Input, 0 ); Scores.Choose( player.Think( mind ).AsSpan( 0, player.Sizes[^1] ), player.Sizes[^1] == 5 ? [3, 2] : [2], choices, 0f, random ); world.Act( 0, choices ); world.Step(); score += world.Reward( 0 ); } while ( !world.Ended( 0 ) );
		if ( score > 0.5f ) won++;
	}
	return won / (double)rounds;
}
{
	// Walk along a corridor to the end that's lit, and press the button of the matching colour there
	var ppo = new Ppo( 4, [3, 2], [32, 32], 1 ); var last = 0.0;
	ppo.Run( Many( i => new Corridor( i ) ), new PpoSettings { Seconds = 6, ReportEvery = 1, Rate = 0.002f, Patience = 0.97f }, x => last = x.AverageReward );
	var won = Won( new NeuralNet( ppo.PolicySizes, ppo.Policy ), i => new Corridor( i ) );
	Check( "the trainer solves a small game, and what it learned works in the game's own network code", last > 0.9 && won > 0.97, $"average score {last:0.00} of about 0.95, won {won:P0}" );

	// The same with numbers of awkward sizes. The scale should be worked out, and still be right for the game
	var awkward = new Ppo( 4, [3, 2], [32, 32], 2 );
	awkward.Run( Many( i => new Corridor( i, awkward: true ) ), new PpoSettings { Seconds = 6, Rate = 0.002f, Patience = 0.97f, Rescale = true }, null );
	won = Won( awkward.PolicyForGame(), i => new Corridor( i, awkward: true ) );
	Check( "learns whatever size the numbers are", won > 0.95, $"won {won:P0}" );
}
{
	// Worlds where nothing happens at first, and too few of them for a whole batch. Afterwards the threads should have gone home
	var ppo = new Ppo( 4, [3, 2], [32, 32], 1, memory: 8 ); var untrained = ppo.PolicyForGame().GetParameters(); var was = ppo.Policy.ToArray();
	ppo.Run( Many( i => new Corridor( i, wait: 40 ), 12 ), new PpoSettings { Seconds = 1, Workers = 4 }, null );
	var busy = Process.GetCurrentProcess().TotalProcessorTime; System.Threading.Thread.Sleep( 500 ); var idle = (Process.GetCurrentProcess().TotalProcessorTime - busy).TotalSeconds / 0.5;
	Check( "it learns from a slow start and a handful of worlds, and stops working when it's done", Apart( untrained, was ) < 1e-6 && !was.SequenceEqual( ppo.Policy ) && ppo.InputScale.Spread.All( s => s == 1f ) && idle < 0.3, $"{idle:0.00} cores busy afterwards" );
}
{
	// A colour is shown once, and asked for later. Only somebody who remembers can do better than half right
	Ppo Learned( int memory, int notes, bool foresee )
	{
		var ppo = new Ppo( 3, [2], [32], 3, null, memory, foresee, foresee ? 1 : 0, notes );
		ppo.Run( Many( i => new Riddle( i ) ), new PpoSettings { Seconds = 6, Rate = 0.003f, Patience = 0.95f, BatchSize = 1024, Horizon = 64, Workers = 4 }, null );
		return ppo;
	}
	double Right( Ppo ppo ) => Won( ppo.PolicyForGame(), i => new Riddle( i ) );
	var (none, memory, notes) = (Right( Learned( 0, 0, false ) ), Right( Learned( 16, 0, false ) ), Right( Learned( 0, 2, false ) ));
	Check( "a memory or notes let it use what it saw earlier", none < 0.6 && memory > 0.95 && notes > 0.95, $"{memory:P0} and {notes:P0} right, against {none:P0} without either" );

	// The same, while also predicting what comes next and keeping a guess at the colour all along
	var seer = Learned( 16, 0, true ); var right = Right( seer );
	var (look, ahead) = (seer.PolicyForGame(), new Foresight( seer.ForesightForGame(), 3, 2, [1f, 1f, 1f] ));
	float Guess( int colour )
	{
		var mind = new float[16];
		for ( var t = 0; t < 6; t++ ) { ((float[])[t == 0 ? colour * 2 - 1 : 0f, 0f, 0.5f]).CopyTo( look.Input, 0 ); look.Think( mind ); }
		return ahead.Next( look.OnItsMind, [2], [0] )[3];
	}
	Check( "it can predict the next moment, and what it can't see, and still can in the game's own network code", right > 0.95 && seer.Guesses > 0.85 && seer.Foresees > 0.3 && Guess( 0 ) < 0.25f && Guess( 1 ) > 0.75f, $"{right:P0} right, sees {seer.Foresees:P0} of changes coming, knows {seer.Guesses:P0} of the colour while it's hidden, and guesses {Guess( 0 ):0.00} for a 0 and {Guess( 1 ):0.00} for a 1" );
}
{
	// Two players who start the same, and live with different people. One's friend always hides in room 2, and the
	// other's in room 5. They look in up to three rooms a round, and only find out by looking
	var born = new NeuralNet( [9, 32, 24, 8], 11, memory: 12 );
	(double Before, double After) Live( int favourite )
	{
		var net = born.Copy(); var life = new LifeLearner( net, [8] ) { Patience = 0.9f }; var room = new byte[1];
		double Found( int rounds, bool learn ) => Enumerable.Range( 0, rounds ).Count( _ =>
		{
			var (mind, found) = (new float[12], false); Array.Clear( net.Input );
			for ( var look = 0; look < 3 && !found; look++ )
			{
				net.Input[8] = look / 3f; Scores.Choose( net.Think( mind ).AsSpan( 0, 8 ), [8], room, 1f, random );
				if ( learn ) life.Did( room );
				Array.Clear( net.Input ); net.Input[room[0]] = 1f; found = room[0] == favourite;
			}
			if ( learn && found ) life.Reward( 1f );
			if ( learn ) life.RoundOver();
			return found;
		} ) / (double)rounds;
		var before = Found( 1000, false ); Found( 60, true ); return (before, Found( 1000, false ));
	}
	var (two, five) = (Live( 2 ), Live( 5 ));
	Check( "two players grow apart by living different lives", two.After > 0.7 && five.After > 0.7 && two.Before < 0.5, $"after 60 rounds, one finds its friend {two.After:P0} of the time and the other {five.After:P0}, up from {two.Before:P0} and {five.Before:P0}" );
}

Console.WriteLine( failed ? "Something is broken." : "All good." );
return failed ? 1 : 0;

sealed class Corridor : IWorld
{
	readonly Random random; readonly bool awkward; int position, lit, colour, steps, wait; float reward; bool over;
	public Corridor( int seed, bool awkward = false, int wait = 0 ) { (random, this.awkward, this.wait) = (new Random( seed ), awkward, wait); Begin(); }
	void Begin() => (position, lit, colour, steps, over) = (random.Next( 3, 8 ), random.Next( 2 ), random.Next( 2 ), 0, false);
	public int Places => 1;
	public bool Playing( int place ) => wait <= 0;
	public void Look( int place, float[] o, int s )
	{
		(o[s], o[s + 1], o[s + 2], o[s + 3]) = (position / 10f, lit * 2 - 1, colour * 2 - 1, steps / 20f);
		if ( awkward ) (o[s], o[s + 1], o[s + 3]) = (o[s] * 4000f + 9000f, o[s + 1] * 0.05f, o[s + 3] * 300f - 700f);
	}
	public void Act( int place, ReadOnlySpan<byte> c )
	{
		position = Math.Clamp( position + c[0] - 1, 0, 10 ); steps++;
		over = position is 0 or 10 || steps >= 20;
		reward = -0.01f + (over && position == lit * 10 && c[1] == colour ? 1f : 0f);
	}
	public void Step() => wait--;
	public float Reward( int place ) => reward;
	public bool Ended( int place ) => over;
	public void Continue() { if ( over ) Begin(); }
}

/// <summary>Shows a colour, waits up to a dozen steps, then asks which it was.</summary>
sealed class Riddle : IWorld
{
	readonly Random random; int wait, colour; bool first, over; float reward;
	public Riddle( int seed ) { random = new Random( seed ); Begin(); }
	void Begin() => (colour, wait, first, over) = (random.Next( 2 ), random.Next( 4, 13 ), true, false);
	public int Places => 1;
	public bool Playing( int place ) => true;
	public void Look( int place, float[] o, int s ) => (o[s], o[s + 1], o[s + 2]) = (first ? colour * 2 - 1 : 0f, wait == 0 ? 1f : 0f, random.NextSingle());
	public void Wonder( int place, Span<float> truth ) { if ( truth.Length > 0 ) truth[0] = colour; }
	public void Act( int place, ReadOnlySpan<byte> c ) { over = wait-- == 0; first = false; reward = !over ? 0f : c[0] == colour ? 1f : -1f; }
	public void Step() { }
	public float Reward( int place ) => reward;
	public bool Ended( int place ) => over;
	public void Continue() { if ( over ) Begin(); }
}
