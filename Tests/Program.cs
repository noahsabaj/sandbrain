using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Sandbrain;

var failed = false;
void Check( string name, bool ok, string detail ) { failed |= !ok; Console.WriteLine( $"{(ok ? "ok  " : "FAIL")} {name}: {detail}" ); }

var random = new Random( 4 );
var sizes = new[] { 50, 33, 17, 11 };
var net = new NeuralNet( sizes, 3 );
var p = net.GetParameters();
for ( var i = 0; i < p.Length; i++ ) p[i] += (random.NextSingle() - 0.5f) * 0.3f;
net.SetParameters( p );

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
var worst = 0f;
for ( var t = 0; t < 50; t++ )
{
	for ( var i = 0; i < sizes[0]; i++ ) net.Input[i] = random.Next( 3 ) == 0 ? 0f : random.NextSingle() * 2f - 1f;
	var want = Simple( p, net.Input.ToArray() );
	var got = net.Think();
	for ( var o = 0; o < want.Length; o++ ) worst = MathF.Max( worst, MathF.Abs( want[o] - got[o] ) );
}
Check( "thinking matches a simple version", worst < 1e-5f, $"largest difference {worst:0.0e+0}" );

for ( var i = 0; i < sizes[0]; i++ ) net.Input[i] = random.NextSingle() * 20000f - 10000f;
Check( "huge inputs don't overflow", net.Think().All( float.IsFinite ), "all outputs are numbers" );

// The learning direction, against slopes measured by nudging each weight. One Adam step moves every
// weight by about the rate, against its slope, so signs are what can be compared from outside.
{
	var x = Enumerable.Range( 0, sizes[0] ).Select( _ => random.NextSingle() * 2f - 1f ).ToArray();
	double Loss( float[] w ) { var y = Simple( w, x ); double max = y.Max(), sum = y.Sum( v => Math.Exp( v - max ) ); return -(y[6] - max - Math.Log( sum )); }
	var copy = net.Copy(); var before = copy.GetParameters();
	var trainer = new NetTrainer( copy ) { Rate = 1e-3f };
	x.CopyTo( copy.Input, 0 ); copy.Think(); trainer.LearnChoice( 0, 11, 6 ); trainer.Step();
	var after = copy.GetParameters(); int right = 0, total = 0;
	for ( var i = 0; i < before.Length; i += 3 )
	{
		var w = before.ToArray(); w[i] += 0.01f; var up = Loss( w ); w[i] -= 0.02f; var down = Loss( w );
		var slope = (up - down) / 0.02;
		if ( Math.Abs( slope ) < 2e-3 ) continue;
		total++; if ( Math.Sign( slope ) == -Math.Sign( after[i] - before[i] ) ) right++;
	}
	Check( "learning goes downhill on every weight", right == total && total > 200, $"{right} of {total}" );
}

{
	var text = net.Save( out var scale ); var loaded = NeuralNet.Load( sizes, scale, text ).GetParameters();
	var off = p.Zip( loaded, ( a, b ) => MathF.Abs( a - b ) ).Max();
	Check( "saving and loading", off <= scale, $"{text.Length / 1024f:0.0} KB of text, largest change {off:0.0e+0}" );
}

// Can it pick up a habit from a few examples, then change its mind?
{
	var live = new LiveClassifier( new NeuralNet( new[] { 12, 32, 8 }, 9 ) ) { Rate = 0.01f };
	var x = new float[12]; var chances = new float[8];
	float Teach( int[] habit, int examples )
	{
		for ( var e = 0; e < examples; e++ )
		{
			var room = random.Next( 4 ); Array.Clear( x ); x[room] = 1f; for ( var i = 4; i < 12; i++ ) x[i] = random.NextSingle() * 0.3f;
			live.Remember( x, habit[room] ); live.Practise( 4 );
		}
		var sure = 0f;
		for ( var room = 0; room < 4; room++ ) { Array.Clear( x ); x[room] = 1f; live.Predict( x, chances ); sure += chances[habit[room]] / 4f; }
		return sure;
	}
	var first = Teach( [3, 1, 7, 0], 20 ); var second = Teach( [5, 1, 2, 6], 25 );
	Check( "learns a habit from 20 examples", first > 0.7f, $"{first:P0} sure" );
	Check( "changes its mind after 25 more", second > 0.6f, $"{second:P0} sure" );
}

{
	// Someone who usually goes left when it's dark, and one time in five stops to look about
	var copycat = new LiveImitator( 3, [3, 2], 24 ); var x = new float[3]; var did = new byte[2];
	for ( var i = 0; i < 1500; i++ )
	{
		x[0] = random.Next( 2 ); x[1] = random.NextSingle(); x[2] = 1f;
		did[0] = (byte)(x[0] > 0.5f ? (random.NextSingle() < 0.8f ? 0 : 2) : 1); did[1] = (byte)(random.NextSingle() < 0.2f ? 1 : 0);
		copycat.Watch( x, did ); copycat.Practise();
	}
	int lefts = 0, looks = 0; x[0] = 1f;
	for ( var i = 0; i < 4000; i++ ) { x[1] = random.NextSingle(); copycat.Imitate( x, did ); if ( did[0] == 0 ) lefts++; if ( did[1] == 1 ) looks++; }
	Check( "imitates someone, quirks and all", Math.Abs( lefts / 4000.0 - 0.8 ) < 0.08 && Math.Abs( looks / 4000.0 - 0.2 ) < 0.07, $"goes left {lefts / 40.0:0}% (they do 80%), looks about {looks / 40.0:0}% (they do 20%)" );
}

{
	// The trainer's fast network against the game's own, and its gradients against measured slopes
	var rng = new Rng( 5 ); var fast = new Network( sizes, ref rng, 1f ); var tape = new Network.Tape( fast, 37 );
	for ( var i = 0; i < tape.Input.Length; i++ ) tape.Input[i] = rng.Range( -1f, 1f );
	var output = fast.Forward( tape, 37 ).ToArray(); var plain = new NeuralNet( sizes, fast.Parameters ); var apart = 0f;
	for ( var n = 0; n < 37; n++ )
	{
		Array.Copy( tape.Input, n * sizes[0], plain.Input, 0, sizes[0] ); var y = plain.Think();
		for ( var o = 0; o < sizes[^1]; o++ ) apart = MathF.Max( apart, MathF.Abs( y[o] - output[n * sizes[^1] + o] ) );
	}
	Check( "the trainer's network matches the game's", apart < 1e-5f, $"largest difference {apart:0.0e+0}" );
	var want = output.Select( _ => rng.Range( -1f, 1f ) ).ToArray();
	double Loss() { fast.Changed(); var y = fast.Forward( tape, 37 ); double sum = 0; for ( var i = 0; i < want.Length; i++ ) sum += 0.5 * (y[i] - (double)want[i]) * (y[i] - (double)want[i]); return sum; }
	for ( var i = 0; i < want.Length; i++ ) tape.OutputError[i] = output[i] - want[i];
	fast.Backward( tape, 37 ); double wrong = 0, all = 0;
	for ( var c = 0; c < 300; c++ )
	{
		var i = rng.Int( fast.Parameters.Length ); var was = fast.Parameters[i];
		fast.Parameters[i] = was + 0.004f; var up = Loss(); fast.Parameters[i] = was - 0.004f; var down = Loss(); fast.Parameters[i] = was;
		var slope = (up - down) / 0.008; wrong += (slope - tape.Gradient[i]) * (slope - tape.Gradient[i]); all += slope * slope;
	}
	Check( "its gradients are right", Math.Sqrt( wrong / all ) < 0.005, $"{Math.Sqrt( wrong / all ):P3} off" );
}

{
	// The same checks for a network with a memory, over nine steps for five players, with rounds ending in the middle
	const int players = 5, steps = 9, memory = 7;
	var rng = new Rng( 6 ); var fast = new Network( sizes, ref rng, 1f, memory ); var tape = new Network.Tape( fast, players * steps );
	for ( var i = 0; i < tape.Input.Length; i++ ) tape.Input[i] = rng.Range( -1f, 1f );
	var start = Enumerable.Range( 0, players * memory ).Select( _ => rng.Range( -1f, 1f ) ).ToArray();
	var fresh = Enumerable.Range( 0, players * steps ).Select( _ => rng.Int( 6 ) == 0 ).ToArray();
	var output = fast.Forward( tape, players, steps, start, fresh ).ToArray(); var plain = new NeuralNet( sizes, fast.Parameters, memory ); var apart = 0f;
	for ( var who = 0; who < players; who++ )
	{
		var remembers = start.AsSpan( who * memory, memory ).ToArray();
		for ( var step = 0; step < steps; step++ )
		{
			var n = step * players + who; if ( fresh[n] ) Array.Clear( remembers );
			Array.Copy( tape.Input, n * sizes[0], plain.Input, 0, sizes[0] ); var y = plain.Think( remembers );
			for ( var o = 0; o < sizes[^1]; o++ ) apart = MathF.Max( apart, MathF.Abs( y[o] - output[n * sizes[^1] + o] ) );
		}
	}
	Check( "with a memory, the trainer's network matches the game's", apart < 1e-5f, $"largest difference {apart:0.0e+0}" );
	var want = output.Select( _ => rng.Range( -1f, 1f ) ).ToArray();
	// Part of the mistake is in what the last layer worked from, as it is when they're also learning to predict
	var recall = tape.After.Select( _ => rng.Range( -1f, 1f ) ).ToArray();
	double Loss() { fast.Changed(); var y = fast.Forward( tape, players, steps, start, fresh ); double sum = 0; for ( var i = 0; i < want.Length; i++ ) sum += 0.5 * (y[i] - (double)want[i]) * (y[i] - (double)want[i]); for ( var i = 0; i < recall.Length; i++ ) sum += 0.5 * (tape.After[i] - (double)recall[i]) * (tape.After[i] - (double)recall[i]); return sum; }
	for ( var i = 0; i < want.Length; i++ ) tape.OutputError[i] = output[i] - want[i];
	for ( var i = 0; i < recall.Length; i++ ) tape.AlsoWrong[i] = tape.After[i] - recall[i];
	fast.Backward( tape, players, steps, fresh ); double wrong = 0, all = 0;
	for ( var c = 0; c < 600; c++ )
	{
		var i = rng.Int( fast.Parameters.Length ); var was = fast.Parameters[i];
		fast.Parameters[i] = was + 0.004f; var up = Loss(); fast.Parameters[i] = was - 0.004f; var down = Loss(); fast.Parameters[i] = was;
		var slope = (up - down) / 0.008; wrong += (slope - tape.Gradient[i]) * (slope - tape.Gradient[i]); all += slope * slope;
	}
	Check( "and its gradients are right", Math.Sqrt( wrong / all ) < 0.005, $"{Math.Sqrt( wrong / all ):P3} off" );
	var saved = NeuralNet.Load( sizes, 1f, new NeuralNet( sizes, fast.Parameters, memory ).Save( out var fine ), memory ); _ = saved; _ = fine;
}

{
	// Walk along a corridor to the end that's lit, and press the button of the matching colour there
	var ppo = new Ppo( 4, [3, 2], [32, 32], 1 );
	var last = 0.0;
	ppo.Run( Enumerable.Range( 0, 256 ).Select( i => (IWorld)new Corridor( i ) ).ToArray(), new PpoSettings { Seconds = 6, ReportEvery = 1, Rate = 0.002f, Patience = 0.97f }, p => last = p.AverageReward );
	Check( "the trainer solves a small game", last > 0.9, $"average score {last:0.00} of about 0.95" );
	var played = new NeuralNet( ppo.PolicySizes, ppo.Policy ); var won = 0;
	for ( var r = 0; r < 200; r++ )
	{
		var world = new Corridor( 9000 + r ); var ended = false; var score = 0f;
		while ( !ended ) { world.Look( 0, played.Input, 0 ); var scores = played.Think(); world.Act( 0, [(byte)Scores.Choose( scores, 0, 3, 0f, 0f ), (byte)Scores.Choose( scores, 3, 2, 0f, 0f )] ); world.Step(); score += world.Reward( 0 ); ended = world.Ended( 0 ); }
		if ( score > 0.5f ) won++;
	}
	Check( "what it learned works in the game's own network code", won > 195, $"won {won} of 200" );
}

{
	// The same corridor, but played somewhere else and sent in pieces, as a real game does, with
	// numbers of awkward sizes. The scale should be worked out and still be right once saved
	void Awkward( Corridor world, float[] to ) { world.Look( 0, to, 0 ); to[0] = to[0] * 4000f + 9000f; to[1] *= 0.05f; to[3] = to[3] * 300f - 700f; }
	var ppo = new Ppo( 4, [3, 2], [32, 32], 2 ); var dice = new Random( 8 ); var settings = new PpoSettings { Rate = 0.002f, Patience = 0.97f };
	var elsewhere = Enumerable.Range( 0, 200 ).Select( i => new Corridor( 500 + i ) ).ToArray(); var chances = new float[3];
	for ( var visit = 0; visit < 90; visit++ )
	{
		var brain = ppo.PolicyForGame(); var sent = new List<Fragment>();
		foreach ( var world in elsewhere )
		{
			var f = new Fragment { Steps = 48, Seen = new float[48 * 4], LogChances = new float[48], Rewards = new float[48], Choices = new byte[96], Ended = new bool[48], After = new float[4] };
			for ( var t = 0; t < 48; t++ )
			{
				Awkward( world, brain.Input ); Array.Copy( brain.Input, 0, f.Seen, t * 4, 4 ); var scores = brain.Think();
				for ( var g = 0; g < 2; g++ )
				{
					var part = chances.AsSpan( 0, 3 - g ); Scores.ToChances( scores.AsSpan( g * 3, 3 - g ), part );
					var pick = 0; var r = dice.NextSingle(); while ( pick < part.Length - 1 && (r -= part[pick]) > 0f ) pick++;
					f.Choices[t * 2 + g] = (byte)pick; f.LogChances[t] += MathF.Log( part[pick] );
				}
				world.Act( 0, f.Choices.AsSpan( t * 2, 2 ) ); f.Rewards[t] = world.Reward( 0 ); f.Ended[t] = world.Ended( 0 ); world.Continue();
			}
			Awkward( world, f.After ); sent.Add( f );
		}
		ppo.Study( sent, settings, visit / 90f );
	}
	var text = new NeuralNet( ppo.PolicySizes, ppo.Policy ).Save( out var scale ); var (middle, spread) = ppo.InputScale;
	var played = NeuralNet.Load( ppo.PolicySizes, scale, text ).TakeUnscaled( middle, spread ); var won = 0;
	for ( var r = 0; r < 200; r++ )
	{
		var world = new Corridor( 9000 + r ); var score = 0f;
		do { Awkward( world, played.Input ); var scores = played.Think(); world.Act( 0, [(byte)Scores.Choose( scores, 0, 3, 0f, 0f ), (byte)Scores.Choose( scores, 3, 2, 0f, 0f )] ); score += world.Reward( 0 ); } while ( !world.Ended( 0 ) );
		if ( score > 0.5f ) won++;
	}
	Check( "learns from games played elsewhere, whatever size the numbers are", won > 190, $"won {won} of 200" );
}

{
	// A colour is shown once, and asked for later. Only somebody who remembers can do better than half right
	double Recall( int memory, Ppo ppo )
	{
		var dice = new Random( 5 ); var settings = new PpoSettings { Rate = 0.003f, Patience = 0.95f, BatchSize = 1024, Workers = 4 };
		var games = Enumerable.Range( 0, 256 ).Select( i => new Riddle( i ) ).ToArray(); var minds = games.Select( _ => new float[memory] ).ToArray();
		var chances = new float[2]; double right = 0, asked = 0;
		for ( var visit = 0; visit < 80; visit++ )
		{
			var brain = ppo.PolicyForGame(); var sent = new List<Fragment>(); right = asked = 0;
			for ( var g = 0; g < games.Length; g++ )
			{
				var (world, mind) = (games[g], minds[g]);
				var f = new Fragment { Steps = 50, Seen = new float[150], LogChances = new float[50], Rewards = new float[50], Choices = new byte[50], Ended = new bool[50], After = new float[3], Remembered = mind.ToArray(), Wondered = new float[50] };
				for ( var t = 0; t < 50; t++ )
				{
					world.Look( brain.Input ); Array.Copy( brain.Input, 0, f.Seen, t * 3, 3 ); f.Wondered[t] = world.Colour;
					Scores.ToChances( brain.Think( mind ).AsSpan( 0, 2 ), chances ); var pick = dice.NextSingle() < chances[0] ? 0 : 1;
					f.Choices[t] = (byte)pick; f.LogChances[t] = MathF.Log( chances[pick] );
					if ( world.Asking ) { asked++; if ( pick == world.Colour ) right++; }
					(f.Rewards[t], f.Ended[t]) = world.Answer( pick ); if ( f.Ended[t] ) Array.Clear( mind );
				}
				world.Look( f.After ); sent.Add( f );
			}
			ppo.Study( sent, settings, visit / 80f );
		}
		return right / asked;
	}
	var (forgetful, remembers) = (Recall( 0, new Ppo( 3, [2], [32], 3 ) ), Recall( 16, new Ppo( 3, [2], [32], 3, memory: 16 ) ));
	Check( "a memory lets it use what it saw earlier", remembers > 0.95 && forgetful < 0.6, $"{remembers:P0} right, against {forgetful:P0} without one" );

	// The same, while also predicting what comes next and keeping a guess at the colour all along
	var seer = new Ppo( 3, [2], [32], 3, memory: 16, foresee: true, wonders: 1 );
	var right = Recall( 16, seer );
	Check( "it can predict the next moment, and what it can't see", right > 0.95 && seer.Guesses > 0.9 && seer.Foresees > 0.3, $"{right:P0} right, sees {seer.Foresees:P0} of changes coming, and knows {seer.Guesses:P0} of the colour while it's hidden" );
	var (mind, look, ahead) = (new float[16], seer.PolicyForGame(), seer.ForesightForGame()); var sure = new float[2];
	for ( var colour = 0; colour < 2; colour++ )
	{
		Array.Clear( mind );
		for ( var t = 0; t < 6; t++ ) { look.Input[0] = t == 0 ? colour * 2 - 1 : 0f; look.Input[1] = 0f; look.Input[2] = 0.5f; look.Think( mind ); }
		sure[colour] = new Foresight( ahead, 3, 2, [1f, 1f, 1f] ).Next( look.OnItsMind, [2], [0] )[3];
	}
	Check( "and still can in the game's own network code", sure[0] < 0.25f && sure[1] > 0.75f, $"guesses {sure[0]:0.00} for a 0 and {sure[1]:0.00} for a 1, five steps after seeing it" );
}

{
	// Two players who start the same, and live with different people. One's friend always hides in room 2, and the
	// other's in room 5. They look in up to three rooms a round, and only find out by looking
	var born = new NeuralNet( [9, 32, 24, 8], 11, memory: 12 );
	(double Before, double After) Live( int favourite, int seed )
	{
		var (net, dice) = (born.Copy(), new Random( seed )); var life = new LifeLearner( net, [8] ) { Patience = 0.9f }; var mind = new float[12]; var chances = new float[8];
		double Found( int rounds, bool learn )
		{
			var found = 0;
			for ( var r = 0; r < rounds; r++ )
			{
				Array.Clear( mind ); var last = -1;
				for ( var look = 0; look < 3; look++ )
				{
					Array.Clear( net.Input ); if ( last >= 0 ) net.Input[last] = 1f; net.Input[8] = look / 3f;
					Scores.ToChances( net.Think( mind ).AsSpan( 0, 8 ), chances ); var x = dice.NextSingle(); last = 0; while ( last < 7 && (x -= chances[last]) > 0f ) last++;
					if ( learn ) life.Did( [(byte)last] );
					if ( last != favourite ) continue;
					found++; if ( learn ) life.Reward( 1f ); break;
				}
				if ( learn ) life.RoundOver();
			}
			return found / (double)rounds;
		}
		var before = Found( 1000, false ); Found( 60, true ); return (before, Found( 1000, false ));
	}
	var (two, five) = (Live( 2, 1 ), Live( 5, 2 ));
	Check( "two players grow apart by living different lives", two.After > 0.7 && five.After > 0.7 && two.Before < 0.5, $"after 60 rounds, one finds its friend {two.After:P0} of the time and the other {five.After:P0}, up from {two.Before:P0} and {five.Before:P0}" );
}

{
	var speed = new NeuralNet( new[] { 60, 64, 64, 32 }, 1 ); var trainer = new NetTrainer( speed );
	for ( var i = 0; i < 60; i++ ) speed.Input[i] = random.NextSingle();
	void Time( string name, Action f ) { for ( var i = 0; i < 40000; i++ ) f(); System.Threading.Thread.Sleep( 200 ); for ( var i = 0; i < 20000; i++ ) f(); var c = Stopwatch.StartNew(); for ( var i = 0; i < 40000; i++ ) f(); Console.WriteLine( $"     {name}: {c.Elapsed.TotalMicroseconds / 40000:0.00} us" ); }
	Time( "one thought (60-64-64-32)", () => speed.Think() );
	Time( "learning from one example", () => { speed.Think(); trainer.LearnChoice( 0, 32, 5 ); } );
	var own = new NeuralNet( new[] { 60, 64, 64, 32 }, 1, memory: 32 ); var life = new LifeLearner( own, [16, 16] ); var mine = new float[32]; byte[] did = [3, 4];
	Time( "one thought with a memory", () => own.Think( mine ) );
	Time( "one thought, learning from life", () => { own.Think( mine ); life.Reward( 0.01f ); life.Did( did ); } );
	Time( "one learning step", () => { speed.Think(); trainer.LearnChoice( 0, 32, 5 ); trainer.Step(); } );
}

Console.WriteLine( failed ? "Something is broken." : "All good." );
return failed ? 1 : 0;

sealed class Corridor : IWorld
{
	readonly Random random; int position, lit, colour, steps; float reward; bool over;
	public Corridor( int seed ) { random = new Random( seed ); Begin(); }
	void Begin() { position = random.Next( 3, 8 ); lit = random.Next( 2 ); colour = random.Next( 2 ); steps = 0; over = false; }
	public int Places => 1;
	public bool Playing( int place ) => true;
	public void Look( int place, float[] o, int s ) { o[s] = position / 10f; o[s + 1] = lit * 2 - 1; o[s + 2] = colour * 2 - 1; o[s + 3] = steps / 20f; }
	public void Act( int place, ReadOnlySpan<byte> c )
	{
		position = Math.Clamp( position + c[0] - 1, 0, 10 ); steps++;
		over = position is 0 or 10 || steps >= 20;
		reward = -0.01f + (over && position == lit * 10 && c[1] == colour ? 1f : 0f);
	}
	public void Step() { }
	public float Reward( int place ) => reward;
	public bool Ended( int place ) => over;
	public void Continue() { if ( over ) Begin(); }
}

/// <summary>Shows a colour, waits up to a dozen steps, then asks which it was.</summary>
sealed class Riddle
{
	readonly Random random; int wait; bool first;
	public int Colour { get; private set; }
	public bool Asking => wait == 0;
	public Riddle( int seed ) { random = new Random( seed ); Begin(); }
	void Begin() { Colour = random.Next( 2 ); wait = random.Next( 4, 13 ); first = true; }
	public void Look( float[] o ) { o[0] = first ? Colour * 2 - 1 : 0f; o[1] = Asking ? 1f : 0f; o[2] = random.NextSingle(); }
	public (float, bool) Answer( int pick )
	{
		first = false;
		if ( wait-- > 0 ) return (0f, false);
		var score = pick == Colour ? 1f : -1f; Begin(); return (score, true);
	}
}
