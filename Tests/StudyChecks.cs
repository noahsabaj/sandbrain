using System;
using System.Linq;
using Sandbrain;

static class StudyChecks
{
	static void CheckInputs( Action<string, bool, string> check )
	{
		var random = new Random( 7813 );
		float Number() => random.NextSingle() * 2 - 1;
		System.Numerics.Vector4[] Vectors( int count ) => Enumerable.Range( 0, count )
			.Select( _ => new System.Numerics.Vector4( Number(), Number(), Number(), Number() ) ).ToArray();
		int cases = 0;
		bool equal = true;
		foreach ( int outputs in new[] { 16, 48, 640 } )
		foreach ( int inputs in new[] { 1, 7, 16, 97, 194, 832 } )
		{
			var weights = Vectors( outputs / 4 * inputs );
			var x = Enumerable.Range( 0, inputs ).Select( _ => Number() ).ToArray();
			var a = Vectors( outputs / 4 ); var b = a.ToArray();
			// Include partial rows and accumulated results from earlier pieces of a joined layer.
			for ( int i = 0; i < 13; i++ )
			{
				int first = i == 0 ? 0 : random.Next( inputs );
				int count = i == 0 ? inputs : random.Next( inputs - first + 1 );
				Fast.AddFour( x.AsSpan( first, count ), weights, first, inputs, a );
				Fast.AddInputs( x.AsSpan( first, count ), weights, first, inputs, b );
				equal &= System.Runtime.InteropServices.MemoryMarshal.AsBytes( a.AsSpan() )
					.SequenceEqual( System.Runtime.InteropServices.MemoryMarshal.AsBytes( b.AsSpan() ) );
				cases++;
			}
		}
		bool wide = System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated && System.Runtime.Intrinsics.X86.Fma.IsSupported;
		check( "single-player sums match the portable runtime", equal, $"{cases} exact comparisons, x86 FMA path {wide}" );
	}

	public static void Run( Action<string, bool, string> check, bool gpu )
	{
		CheckInputs( check );
		PlasticChecks.Run( check );
		DiscoveryChecks.Run( check );
		ThinkingChecks.Run( check );
		foreach ( var coupled in new[] { false, true } )
		{
			var plan = Temporal.Clocked( 15, [32, 16], 8, 8, 6, coupled );
			var original = new NeuralNet( plan, new Random( 718 ) ).Taught( [16], [3, 3] );
			var restored = NeuralNet.Load( original.Save( new Label { Name = "two clocks" } ) );
			var brain = new Thinker( restored );
			var rng = new Random( 191 );
			var ok = true;
			for ( int i = 0; i < 65; i++ )
			{
				float[] previous = brain.Remembered[8..];
				for ( int k = 0; k < 15; k++ ) brain.Input[k] = rng.NextSingle() * 2 - 1;
				brain.Input[15] = i % 8 == 0 ? 1 : 0;
				brain.Think();
				ok &= previous.SequenceEqual( brain.Remembered[8..] ) == (i % 8 != 0);
			}
			check( "slow memory writes only on a pulse", ok, plan.Words );
			var cases = new Alternatives( restored, 8 );
			var before = brain.Remembered.ToArray();
			var solo = new Thinker( restored );
			before.CopyTo( solo.Remembered, 0 );
			cases.Begin( brain );
			for ( int k = 0; k < 8; k++ ) cases.Input( k )[1] = k;
			cases.Input( 6 ).CopyTo( solo.Input, 0 );
			cases.Sample( new Random( 270 ), 1 );
			byte[] first = new byte[2], second = new byte[2];
			Scores.Choose( solo.Think(), restored.Decides.Lengths, first, 1, new Random( 270 ) );
			ok = before.SequenceEqual( brain.Remembered );
			cases.Commit( 6, brain, second );
			double diff = solo.Remembered.Zip( brain.Remembered, ( a, b ) => Math.Abs( a - b ) ).Max();
			ok &= brain.OnItsMind.ToArray().Zip( solo.OnItsMind.ToArray(), ( a, b ) => Math.Abs( a - b ) ).Max() < 1e-5;
			ok &= brain.ThoughtWith == restored && brain.Input.SequenceEqual( solo.Input );
			check( "a rejected branch never writes live memory", ok && first.SequenceEqual( second ) && diff < 1e-5, $"maximum gap {diff:g2}" );
		}
		var all = new NeuralNet( [9, 16, 8], 31, 8 ).Taught( [9], [3, 2, 3] );
		var a1 = new Thinker( all );
		var a2 = new Thinker( Temporal.Actions( all, 2 ) );
		var selected = Temporal.SelectOutputs( all, [("chosen rows", 3)], [7, 0, 3] );
		var sparse = new Thinker( selected );
		bool matches = true;
		var same = true;
		for ( int t = 0; t < 32; t++ )
		{
			a1.Input[3] = a2.Input[3] = sparse.Input[3] = t * .017f;
			sparse.Think();
			same &= a1.Think().Take( 5 ).SequenceEqual( a2.Think() ) && a1.Remembered.SequenceEqual( a2.Remembered );
			matches &= sparse.Output.SequenceEqual( new[] { a1.Output[7], a1.Output[0], a1.Output[3] } ) && sparse.Remembered.SequenceEqual( a1.Remembered );
		}
		check( "deleting prediction heads preserves every control", same, "32 recurrent steps" );
		bool outside = false;
		try { Temporal.SelectOutputs( all, [1], [8] ); } catch ( ArgumentOutOfRangeException ) { outside = true; }
		check( "exported noncontiguous logits keep their exact order and memory", matches && outside, "7, 0, 3 selected, index 8 rejected" );
		var readout = new Ridge( 2, 2 );
		readout.Add( [1, 0, 0, 1], [2, 3, -3, 4] );
		readout.Add( [1, 0, 0, 1], [2, 3, -3, 4] );
		var layer = new Thinker( readout.Fit( .5 ) );
		layer.Input[0] = 1; layer.Input[1] = -2; layer.Think();
		check( "the regularized linear readout has the analytic solution", Math.Abs( layer.Output[0] - 4 ) < 1e-5 && Math.Abs( layer.Output[1] + 2.5f ) < 1e-5, string.Join( ", ", layer.Output ) );

		var line = new NeuralNet( [2, 1], new float[3] );
		float[] Fit( int rows )
		{
			var learner = new BatchLearner( line, rows );
			for ( int j = 0; j < rows; j++ ) learner.Input[2 * j] = .01f;
			for ( int n = 0; n < 4; n++ )
			{
				var y = learner.Predict( rows );
				for ( int i = 0; i < rows; i++ ) learner.OutputGradient[i] = (y[i] - .1f) * .001f;
				learner.Update( .005f );
			}
			return learner.Snapshot().GetParameters();
		}
		var delta = Fit( 1 ).Zip( Fit( 128 ), ( a, b ) => Math.Abs( a - b ) ).Max();
		check( "replicating examples leaves a mean-loss update unchanged", delta < 1e-6, $"maximum gap {delta:g2}" );
		var active = new BatchLearner( new NeuralNet( [2, 16, 3], 33 ), 8 );
		static void Step( BatchLearner net, float scale )
		{
			for ( int i = 0; i < 8; i++ ) net.Input[i] = (i - 3) * .17f;
			var output = net.Predict( 4 );
			for ( int i = 0; i < 12; i++ ) net.OutputGradient[i] = scale * output[i] + .03f;
			net.Update( .003f );
		}
		Step( active, .5f );
		Step( active, -.8f );
		var carried = BatchLearner.Resume( active.Keep(), 16 );
		Step( active, .1f );
		Step( carried, .1f );
		bool rejected = false;
		try { BatchLearner.Resume( active.Snapshot().Save( new Label { Name = "inference" } ), 8 ); }
		catch ( ArgumentException ) { rejected = true; }
		check( "a resumed supervised step preserves the optimizer", rejected && active.Snapshot().GetParameters().SequenceEqual( carried.Snapshot().GetParameters() ), "different capacity, same next update" );

		var f = Temporal.Feedback( 8, 16, 12, 4, 6 );
		var sample = new Thinker( new NeuralNet( f, new Random( 12 ) ) );
		for ( int i = 0; i < 100; i++ ) sample.Think();
		long start = GC.GetAllocatedBytesForCurrentThread();
		for ( int i = 0; i < 500; i++ ) sample.Think();
		long bytes = GC.GetAllocatedBytesForCurrentThread() - start;
		check( "recurrent inference reuses its workspace", bytes == 0, $"{bytes} managed bytes for 500 calls" );
		var train = new GpuPlan( f, "f16", 8192, 16 );
		var frozen = new GpuPlan( f, "f16", 8192, 16, true );
		check( "inference skips the backward workspace", frozen.Bytes < train.Bytes && frozen.Wrongs.Count == 0 && train.Values.All( x => frozen.Values[x.Key] == x.Value ), $"{train.Bytes} -> {frozen.Bytes} bytes" );
		TestLastBatch( check, false );
		if ( gpu )
		{
			TestLastBatch( check, true );
			TestPipelines( check );
			TestMasks( check );
			TestReference( check );
			TestAvailability( check );
			TestRivalGroup( check );
			TestProtectedPolicy( check );
			TestProtectedSlopes( check );
			TestRollouts( check );
		}
	}

	sealed class Segments( Dials game, ulong fresh ) : ICardWorld
	{
		public int Players => game.Players;
		public int Apart => game.Apart;
		public ulong Sees => game.Sees;
		public ulong Afresh => fresh;
		public ulong Chosen => game.Chosen;
		public ulong Rewards => game.Rewards;
		public ulong Ended => game.Ended;
		public void Step( Gpu.List list ) => game.Step( list );
	}

	static void TestRollouts( Action<string, bool, string> check )
	{
		const int steps = 16, each = steps + 1;
		var kind = new Kind { Sees = [Dials.Seen], Decides = [3, 2], Plan = Temporal.Feedback( Dials.Seen, 16, 12, 8, 5 ) };
		var training = new Ppo( kind, 22 ) { Stretch = steps };
		var frozen = new Ppo( kind, 22 ) { Stretch = steps };
		using var full = training.OnCard( Dials.Many );
		using var sampler = frozen.OnCard( Dials.Many, true );
		Segments Make( Gpu device )
		{
			var flags = device.Card( Dials.Many * 4 );
			device.Send<float>( Enumerable.Range( 0, Dials.Many ).Select( i => (float)(i % 2) ).ToArray(), flags );
			return new( new Dials( device ), flags.Address );
		}
		full.Continuation = .72f;
		sampler.SaveContexts = true;
		full.Practise( Make( full.Card ), steps, .9f );
		sampler.Collect( Make( sampler.Card ), steps );
		var sample = sampler.Card.Fetch<byte>( sampler.choices );
		var did = full.Card.Fetch<byte>( full.choices );
		var predicted = sampler.Card.Fetch<float>( sampler.values );
		var v = full.Card.Fetch<float>( full.values );
		var r = full.Card.Fetch<float>( full.returns );
		var saved = sampler.Card.Fetch<float>( sampler.remembered );
		var memory = full.Card.Fetch<float>( full.remembered );
		double delta = 0, boundary = 0;
		int soft = 0, hard = 0, mismatches = 0;
		for ( int p = 0; p < Dials.Many; p++ )
		{
			for ( int t = 0; t < steps; t++ )
			{
				var row = p * each + t;
				delta = Math.Max( delta, Math.Abs( v[row] - predicted[row] ) );
				if ( did[2 * row] != sample[2 * row] || did[2 * row + 1] != sample[2 * row + 1] ) mismatches++;
				if ( (p + t + 1) % 5 != 0 ) continue;
				var reward = did[2 * row] - .5 * did[2 * row + 1] + p % 3;
				if ( p % 2 == 0 ) { reward += .72 * v[row + 1]; soft++; }
				else hard++;
				boundary = Math.Max( boundary, Math.Abs( reward - r[row] ) );
			}
		}
		var gap = saved.Zip( memory, ( a, b ) => Math.Abs( a - b ) ).Max();
		check( "frozen and training rollouts agree", mismatches == 0 && delta < 1e-5 && gap < 1e-5 && sampler.logChances.Bytes == 0, $"controls {mismatches}, values {delta:g3}, memory {gap:g3}" );
		check( "only continuing segments receive the next value", hard > 0 && soft > 0 && boundary < 1e-5, $"{soft} soft, {hard} hard, largest error {boundary:g4}" );
		bool caught = false;
		try { sampler.SaveContexts = false; } catch ( InvalidOperationException ) { caught = true; }
		check( "a frozen rollout keeps its allocated layout", caught, "no change after allocation" );
	}

	static Ppo NewStudent( int steps ) => new( new Kind { Sees = [Dials.Seen], Decides = [3, 2], Hidden = [16] }, 8 ) { Stretch = steps };

	static Dials MaskSecond( Gpu gpu )
	{
		var flags = gpu.Card( Dials.Many * 8L );
		gpu.Send<float>( Enumerable.Range( 0, Dials.Many * 2 ).Select( i => i < Dials.Many ? 1f : 0f ).ToArray(), flags );
		return new Dials( gpu ) { Enabled = flags.Address };
	}

	static void TestPipelines( Action<string, bool, string> check )
	{
		using var gpu = Gpu.Find();
		var buffer = gpu.Card( Gpu.Tile * 4 );
		int requests = 0;
		nint Fill( string key, int count, int value ) => gpu.Program( key, 1, count, k =>
		{
			requests++;
			k.Store( k.Given( 0 ), k.Index, k.Const( "f32", value ) );
		} );
		var a = Fill( "first", 64, 3 );
		var b = Fill( "second", 64, 3 );
		var c = Fill( "second", 32, 3 );
		var d = Fill( "different value", 64, 5 );
		_ = Fill( "first", 64, 3 );
		check( "identical programs share a device pipeline", requests == 4 && a == b && gpu.Reused == 1 && gpu.Compiled == 3,
			$"{requests} generated, {gpu.Compiled} compiled, {gpu.Reused} reused" );
		var list = gpu.New();
		list.Run( d, (1, 1, 1), buffer.Address ).Wait().Run( c, (1, 1, 1), buffer.Address ).Start();
		var values = gpu.Fetch<float>( buffer );
		check( "a workgroup size or constant cannot alias a different program",
			values.Take( 32 ).All( x => x == 3f ) && values.Skip( 32 ).Take( 32 ).All( x => x == 5f ), $"{values[0]}, {values[31]}, {values[32]}, {values[63]}" );
		gpu.Dispose(); // The closing using statement must be safe as well.
	}

	static void TestRivalGroup( Action<string, bool, string> check )
	{
		using var gpu = Gpu.Find();
		const int n = Gpu.Tile, apart = n * 5;
		var seen = gpu.Card( apart * 9L * 4 );
		var a = gpu.Card( apart * 4L );
		var b = gpu.Card( apart * 4L );
		var serial = gpu.Card( apart * 8L );
		var shared = gpu.Card( apart * 8L );
		var rng = new Random( 3311 );
		var sentinel = Enumerable.Repeat( -1f, apart * 2 ).ToArray();
		gpu.Send<float>( sentinel, serial ); gpu.Send<float>( sentinel, shared );
		var actors = new[]
		{
			new NeuralNet( [9, 32, 16, 5], 1, 8 ), new NeuralNet( [9, 16, 5], 2 ),
			new NeuralNet( Plastic.Programmed( 9, 16, 32, 8, 5, 0f, true ), rng )
		}.Select( a => a.Taught( [9], [3, 2], "r" ) ).ToArray();
		GpuRival[] Rivals() => actors.Select( (x, i) => new GpuRival( gpu, x, i == 1 ? 2 * n : n ) ).ToArray();
		var left = Rivals(); var right = Rivals();
		bool rejects = false;
		try { right[0].Refresh( actors[2] ); } catch ( ArgumentException ) { rejects = true; }
		check( "rival refresh rejects a different recurrent graph", rejects, "same inputs and decisions" );
		// Noncontiguous, out of order, with one unused lane range and two reset signals.
		var group = new GpuRival.Group( apart, (right[2],4*n,a.Address), (right[0],0,a.Address), (right[1],2*n,b.Address) );
		int caught = 0;
		foreach ( var (last, at) in new[] { (right[0],n), (right[2],n-1), (right[2],4*n+1), (right[1],-1) } )
			try { _ = new GpuRival.Group( apart, (right[0],0,a.Address), (last,at,b.Address) ); }
			catch ( ArgumentException ) { caught++; }
		check( "grouped rivals reject overlapping state or output ranges", caught == 4, $"{caught} invalid arrangements rejected" );
		bool ok = true;
		for ( int t = 0; t < 12; t++ )
		{
			if ( t == 5 )
			{
				var previous = gpu.Fetch<float>( right[2].Carry.State );
				var parameters = actors[2].GetParameters();
				Array.Clear( parameters );
				parameters[^4]=parameters[^1]=60f;
				var changed = new NeuralNet( actors[2].Plan, parameters ).Taught( actors[2].Sees, actors[2].Decides, "r" );
				left[2].Refresh( changed ); right[2].Refresh( changed );
				ok &= previous.SequenceEqual( gpu.Fetch<float>( right[2].Carry.State ) );
			}
			gpu.Send<float>( Enumerable.Range( 0, apart * 9 ).Select( _ => rng.NextSingle() * 2 - 1 ).ToArray(), seen );
			float[] Stops( int stride ) => Enumerable.Range( 0, apart ).Select( i => t == 0 || (t+i)%stride == 0 ? 1f : 0f ).ToArray();
			gpu.Send<float>( Stops( 3 ), a ); gpu.Send<float>( Stops( 7 ), b );
			left[1].DrawGroup = right[1].DrawGroup = t < 6 ? 1 : 2;
			var list = gpu.New();
			for ( int i = 0; i < 3; i++ ) left[i].Play( list, seen.Address, i == 1 ? b.Address : a.Address, serial.Address, i*2*n, apart );
			group.Play( list, seen.Address, shared.Address );
			list.Start();
			var moves = gpu.Fetch<float>( shared );
			if ( t >= 5 ) ok &= moves.Skip( 4*n ).Take( n ).All( x => x==1f ) && moves.Skip( apart+4*n ).Take( n ).All( x => x==1f );
			ok &= moves.SequenceEqual( gpu.Fetch<float>( serial ) ) && moves.Skip( n ).Take( n ).All( x => x == -1f );
			foreach ( int i in new[] { 0, 2 } )
				ok &= gpu.Fetch<float>( right[i].Carry.State ).SequenceEqual( gpu.Fetch<float>( left[i].Carry.State ) );
		}
		check( "parallel rivals reproduce serial actions and memory", ok, "12 decisions with resets, stateful and stateless opponents" );
		// Fixed, uniform logits make the test independent of floating-point dot products.
		var uniform = new NeuralNet( actors[0].Plan, new float[actors[0].GetParameters().Length] ).Taught( [9], [3, 2], "r" );
		var twins = new GpuRival( gpu, uniform, n ) { DrawGroup = 2 };
		var repeat = new GpuRival( gpu, uniform, n ) { DrawGroup = 2 };
		var different = new GpuRival( gpu, uniform, n ) { DrawGroup = 2 };
		var record = gpu.New();
		twins.Think( record, seen.Address, a.Address, 0, apart );
		twins.Choose( record.Wait(), serial.Address, 0, apart, 0 );
		repeat.Think( record, seen.Address, a.Address, 0, apart );
		repeat.Choose( record.Wait(), serial.Address, n, apart, 0 );
		different.Play( record, seen.Address, a.Address, serial.Address, 2*n, apart );
		record.Start();
		var choices = gpu.Fetch<float>( serial );
		var all = Enumerable.Range( 0, 2*n ).Select( i => i/n*apart + i%n ).ToArray();
		int acrossRoles = all.Count( i => choices[i] != choices[i+2*n] );
		check( "paired choices share draws and the opposite side has an independent stream",
			all.All( i => choices[i] == choices[i^1] && choices[i] == choices[i+n] ) && acrossRoles > n/4,
			$"{acrossRoles} of {all.Length} groups differed across roles" );
	}

	static void TestLastBatch( Action<string, bool, string> check, bool graphics )
	{
		int count = 0;
		bool finite = true;
		foreach ( var plan in new[] { Plan.Usual( [Dials.Seen, 16, 5] ), Temporal.Feedback( Dials.Seen, 16, 12, 8, 5 ) } )
		{
			var ppo = new Ppo( new Kind { Sees = [Dials.Seen], Decides = [3, 2], Plan = plan }, 457 ) { Stretch = 32 };
			ppo.Peek = values =>
			{
				finite &= values.All( a => a.All( float.IsFinite ) );
				count++;
			};
			var samples = Enumerable.Range( 0, 5 ).Select( i =>
			{
				var x = new Fragment( ppo.Kind );
				x.See( Enumerable.Repeat( i*.1f, Dials.Seen ).ToArray() );
				x.Rewards[0] = i - 2;
				x.LogChances[0] = -1.79f;
				x.Ended[0] = 1;
				x.Steps = 1;
				return x;
			} ).ToArray();
			// Five pieces, batches of two, two epochs. The last update has one piece.
			ppo.Study( samples, new PpoSettings { Graphics=graphics, BatchSize=2*ppo.Along, Workers=1, Epochs=2 }, 0 );
			ppo.Dismiss();
		}
		check( "the last incomplete batch is learned on " + (graphics ? "the card" : "the processor"),
			finite && count == 12, $"{count} updates for a stateless and a recurrent policy" );
	}

	static void TestProtectedPolicy( Action<string, bool, string> check )
	{
		const int n = Dials.Many, steps = 8;
		var student = NewStudent( steps );
		float[][] Parts() => student.policy.Pieces( "" ).Take( 3 ).Select( x => ((float[])x.Item2).ToArray() ).ToArray();
		var flags = Enumerable.Range( 0, student.policy.Parameters.Length ).Select( i => (i%5) == 0 ).ToArray();
		// Nonzero moments must not move a frozen weight. A zero gradient alone cannot ensure this.
		foreach ( var item in student.policy.Pieces( "" ).Skip( 1 ).Take( 2 ) ) Array.Fill( (float[])item.Item2, .0125f );
		var before = Parts();
		var critic = student.value.Parameters.ToArray();
		using var device = student.OnCard( n );
		bool early = false, duplicate = false;
		try { device.RestrictPolicy( flags[1..] ); } catch ( ArgumentException ) { early = true; }
		device.RestrictPolicy( flags );
		try { device.RestrictPolicy( flags ); } catch ( InvalidOperationException ) { duplicate = true; }
		var game = new Dials( device.Card );
		for ( int i = 0; i < 4; i++ )
		{
			var (mean, sd, _) = device.Practise( game, steps, .9f );
			device.Learn( device.RolloutPieces( n, steps ), new Aim( mean, sd, .01f, .001f ) );
		}
		device.Finish();
		var after = Parts();
		int differences = 0, protectedChanges = 0;
		for ( int j = 0; j < flags.Length; j++ )
		{
			if ( flags[j] ) differences += before[0][j] != after[0][j] ? 1 : 0;
			else for ( int k = 0; k < 3; k++ ) protectedChanges += before[k][j] != after[k][j] ? 1 : 0;
		}
		check( "training preserves frozen weights and moments exactly", early && duplicate && protectedChanges == 0 &&
			differences == flags.Count( x => x ) && !critic.SequenceEqual( student.value.Parameters ),
			$"{differences} active weights changed, {protectedChanges} frozen scalars changed" );
	}

	static void TestProtectedSlopes( Action<string,bool,string> check )
	{
		const int steps = 8, n = Dials.Many;
		bool ok = true;
		int comparisons = 0;
		foreach ( int target in new[] { -1, 0, 2, 4, 5 } )
		{
			var kind = new Kind { Sees = [Dials.Seen], Decides = [3, 2], Plan = Plastic.Programmed( Dials.Seen, 16, 12, 8, 5 ) };
			var plan = kind.Plan.Layers;
			var flags = plan.SelectMany( ( l, index ) => Enumerable.Range( 0,(l.From+1)*l.To )
				.Select( j => target == index || (target==5 && index==4 && j==l.From*l.To) ) ).ToArray();
			(double Loss, float[][] Data, float[] Gradient) Run(bool skip)
			{
				var learner = new Ppo( kind, 24 ) { Stretch = steps };
				using var gpu = learner.OnCard( n );
				var game = new Dials( gpu.Card );
				gpu.RestrictPolicy( flags,skip );
				float[] slope = null;
				for ( int pass=0; pass<3;pass++ )
				{
					if(pass==2) learner.Peek = x=>slope=x[0];
					var (mean,sd,_)=gpu.Practise( game,steps,.9f );
					gpu.Learn( gpu.RolloutPieces( n,steps ), new Aim(mean,sd,.01f,.001f) );
				}
				gpu.Finish();
				var data=new[]{ learner.policy,learner.value }.SelectMany(net=>net.Pieces("").Take(3))
					.Select(item=>((float[])item.Item2).ToArray()).ToArray();
				return (data[0].Sum(x=>(double)x*x),data,slope);
			}
			var a=Run(false);var b=Run(true);
			ok &= double.IsFinite(a.Loss) && a.Loss==b.Loss && a.Gradient.SequenceEqual(b.Gradient);
			for(int i=0;i<a.Data.Length;i++)
			{
				ok &= a.Data[i].SequenceEqual(b.Data[i]);
				comparisons+=a.Data[i].Length;
			}
		}
		check( "skipping frozen parameter derivatives preserves the complete update and diagnostics",ok,
			$"{comparisons} scalars in actor, value and both moments with five masks" );
	}

	static void TestAvailability( Action<string, bool, string> check )
	{
		const int steps = 8, n = Dials.Many;
		var student = NewStudent( steps );
		Array.Clear( student.policy.Parameters );
		student.policy.Parameters[^2] = 20;
		student.policy.Changed();
		using var device = student.OnCard( n );
		bool early = false, duplicate = false;
		try { device.BalanceAvailability( 3, .1f ); } catch ( InvalidOperationException ) { early = true; }
		var flags = device.Card.Card( n * 8L );
		device.Card.Send<float>( Enumerable.Range( 0, 2 * n ).Select( i => i < n || i % 4 == 0 ? 1f : 0f ).ToArray(), flags );
		var game = new Dials( device.Card ) { Enabled = flags.Address };
		device.Practise( game, steps, .9f );
		var data = device.BalanceAvailability( 3, .1f );
		try { device.BalanceAvailability( 3, .1f ); } catch ( InvalidOperationException ) { duplicate = true; }
		check( "group frequency ignores bootstrap rows and unavailable decisions", early && duplicate &&
			data[0] == (1f, 1f) && data[1] == (.25f, 2f), $"first {data[0]}, second {data[1]}" );
		float[] gradient = null;
		student.Peek = values => gradient = values[0];
		device.Learn( device.RolloutPieces( n, steps ), new Aim( 0, 1e10f, 0, .001f ) );
		device.Finish();
		var bias = gradient[^5..];
		// 1/4 enabled, multiplier 2, regularizer .1 * .75 and a probability gap of .5.
		check( "a saturated rare control can recover while common controls receive no pressure",
			bias.Take( 3 ).All( x => Math.Abs( x ) < 1e-6 ) && Math.Abs( bias[3] - .01875f ) < .0002f
			&& Math.Abs( bias[4] + .01875f ) < .0002f, string.Join( ",", bias ) );
	}

	static void TestReference( Action<string, bool, string> check )
	{
		const int steps = 16, many = Dials.Many;
		var student = new Ppo( new Kind { Sees = [Dials.Seen], Decides = [("guess", 3), ("act", 2)], Hidden = [16] }, 8 ) { Stretch = steps };
		var kind = student.Kind;
		using var device = student.OnCard( many );
		var game = MaskSecond( device.Card );
		const int outputs = 5 + 64;
		var weights = new float[(Dials.Seen + 1) * outputs];
		weights[^outputs] = weights[^(outputs - 3)] = 16f;
		var teacher = new NeuralNet( [Dials.Seen, outputs], weights ).Taught( kind.Sees, [.. kind.Decides, ("estimated state", 64)], kind.Rules );
		bool invalid = false;
		try { _ = new GpuRival( device.Card, teacher, many, 4 ); } catch ( ArgumentException ) { invalid = true; }
		check( "rival scope cannot exceed the available action groups", invalid, "three outputs, four requested" );
		device.Follow( teacher, [1f, 1f] );
		device.Practise( game, steps, .9f );
		float[] result = null;
		student.Peek = gradients => result = gradients[0];
		// Isolate the imitation derivative by suppressing the return and entropy terms.
		var batch = device.RolloutPieces( many, steps );
		var rejected = false;
		try { device.Learn( [new Piece( 0, steps, 0 )], new Aim( 0, 1, 0, .001f ) ); }
		catch ( ArgumentException ) { rejected = true; }
		check( "stateless training includes every decision and skips bootstrap rows", rejected && batch.Length == many * steps &&
			batch.Select( ( x, i ) => x.From == i + i / steps && x.Steps == 1 ).All( x => x ), $"{batch.Length} one-step pieces" );
		device.Learn( batch, new Aim( 0, 1e10f, 0f, .001f ) );
		device.Finish();
		var bias = result[^5..];
		check( "the reference pulls a legal choice toward the teacher and leaves masked choices alone",
			Math.Abs( bias[0] + 2f / 3 ) < .04f && Math.Abs( bias[1] - 1f / 3 ) < .04f && Math.Abs( bias[2] - 1f / 3 ) < .04f && bias[3] == 0 && bias[4] == 0,
			string.Join( ", ", bias ) );
	}

	static void TestMasks( Action<string, bool, string> check )
	{
		const int steps = 32, many = Dials.Many;
		var (baseline, masked) = (NewStudent( steps ), NewStudent( steps ));
		using var plain = baseline.OnCard( many );
		using var card = masked.OnCard( many );
		var world = MaskSecond( card.Card );
		var extra = card.Card.Card( many * (steps + 1) * 4 );
		card.Card.Send<float>( Enumerable.Repeat( .125f, many * (steps + 1) ).ToArray(), extra );
		card.PolicyBonus = extra.Address;
		// Keep the GAE shader identical. A different fused multiply-add schedule can differ by a few ulps.
		plain.PolicyBonus = plain.Card.Card( many * (steps + 1) * 4 ).Address;
		var reference = plain.Practise( new Dials( plain.Card ), steps, .9f );
		var sample = card.Practise( world, steps, .9f );
		var pick = card.Card.Fetch<byte>( card.choices );
		var old = plain.Card.Fetch<float>( plain.returns );
		var current = card.Card.Fetch<float>( card.returns );
		var values = card.Card.Fetch<float>( card.advantages );
		var baseValue = plain.Card.Fetch<float>( plain.advantages );
		var ok = sample.Reward == reference.Reward;
		double returns = 0, bonus = 0; int bad = 0;
		for ( int i = 0; i < many * (steps + 1); i++ )
		{
			if ( i % (steps + 1) == steps ) continue;
			if ( pick[2 * i] >= 3 || pick[2 * i + 1] != 255 ) bad++;
			returns = Math.Max( returns, Math.Abs( old[i] - current[i] ) );
			bonus = Math.Max( bonus, Math.Abs( values[i] - baseValue[i] - .125f ) );
		}
		var pieces = card.RolloutPieces( many, steps );
		float[] slope = null;
		masked.Peek = x => slope = x[0];
		card.Learn( pieces, new Aim( sample.Average, sample.Deviation, .03f, .001f ) );
		var move = card.Finish().Moved;
		var last = slope.AsSpan( slope.Length - 85, 85 );
		ok &= bad == 0 && returns == 0 && bonus < 2e-5;
		ok &= last[..48].ToArray().Any( x => x != 0 ) && last[48..80].ToArray().All( x => x == 0 ) && last[^2] == 0 && last[^1] == 0;
		check( "ignored heads get zero credit, actor bonuses leave returns intact", ok && Math.Abs( move ) < 1e-4, $"approximate KL {move:g3}, reward difference {sample.Reward - reference.Reward:g4}, bad masks {bad}, returns {returns:g3}, credit error {bonus:g3}, active {last[..48].ToArray().Max( Math.Abs ):g4}, ignored {last[48..80].ToArray().Max( Math.Abs ):g4} biases {last[^2]},{last[^1]}" );
	}
}
