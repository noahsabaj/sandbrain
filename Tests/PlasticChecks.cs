using System;
using System.Linq;
using Sandbrain;
using static Test;

static class PlasticChecks
{
	public static void Run( Action<string, bool, string> check )
	{
		var rng = new Random( 90907 );
		Kind KindOf( int h, int l, int cells, bool plastic = true, bool writes = false, int outputs = 7 ) => new()
		{
			Name = "spec", Rules = "r", Sees = [14], Decides = [2, 2, 3], Hidden = [h, l], Memory = cells,
			Plan = plastic ? Plastic.Programmed( 14, h, l, cells, outputs, 0f, writes ) : Temporal.Feedback( 14, h, l, cells, outputs )
		};
		float[] Values( int length ) => Signed( rng, length );
		var normal = Values( 16 + 8 * 2 );
		var direction = Values( 7 );
		const float intercept = .15f;
		var kind = KindOf( 32, 16, 8 );
		var student = new Ppo( kind, 715 );
		var actor = student.ForGame();
		foreach ( bool raw in new[] { false, true } )
		{
			float[] vector = raw ? [.. Values( 14 ), .. normal] : normal;
			var edited = Plastic.Gate( actor, vector, intercept, direction );
			var test = new Thinker( NeuralNet.Load( edited.Save( new Label { Name = "edited" }, exact: true ) ) );
			var old = new Thinker( actor ); float gap = 0;
			for ( int t = 0; t < 64; t++ )
			{
				Values( 14 ).CopyTo( old.Input, 0 ); old.Input.CopyTo( test.Input, 0 );
				var baseScores = old.Think(); var measured = test.Think();
				float[] x = raw ? [.. old.Input, .. old.OnItsMind] : old.OnItsMind.ToArray();
				var gate = 1f / (1f + MathF.Exp( -(intercept + x.Zip( vector, (a,b) => a*b ).Sum()) ));
				for ( int i = 0; i < measured.Length; i++ )
					gap = Math.Max( gap, Math.Abs( measured[i] - baseScores[i] - direction[i] * gate ) );
				if ( !test.Remembered.SequenceEqual( old.Remembered ) ) throw new InvalidOperationException();
			}
			check( "compiled conditional weight edit preserves memory", gap < .00001f, $"raw inputs {raw}, largest difference {gap:g4}" );
		}
		foreach ( var (dynamic, writes, add) in new[] { (false,false,false), (true,false,false),
			(false,false,true), (true,false,true), (true,true,true) } )
		{
			var before = new Ppo( KindOf( 32, 16, 8, dynamic, writes ), 11 );
			foreach ( var net in new[] { before.policy, before.value } ) for ( int j = 1; j < 3; j++ )
			{
				var buffer = (float[])net.Pieces( "" )[j].Item2;
				for ( int k = 0; k < buffer.Length; k++ ) buffer[k] = rng.NextSingle();
			}
			var newer = KindOf( 48, 32, 16, true, add );
			var body = Ppo.GrowFeedback( before.Keep(), newer, 12 );
			var restored = new Ppo( newer, 1001 );
			restored.Resume( body.Keep() );
			var left = new Thinker( before.ForGame() ); var right = new Thinker( restored.ForGame() );
			var v0 = new Thinker( new NeuralNet( before.value.Plan, before.value.Parameters ) );
			var v1 = new Thinker( new NeuralNet( restored.value.Plan, restored.value.Parameters ) );
			double worst = 0;
			for ( int n = 0; n < 80; n++ )
			{
				Values( 14 ).CopyTo( left.Input, 0 ); left.Input.CopyTo( right.Input, 0 );
				var x = left.Think(); var y = right.Think();
				worst = Math.Max( worst, Apart( x, y ) );
				worst = Math.Max( worst, Apart( left.Remembered.AsSpan( 0, 8 ), right.Remembered.AsSpan( 0, 8 ) ) );
				left.OnItsMind.CopyTo( v0.Input ); right.OnItsMind.CopyTo( v1.Input );
				worst = Math.Max( worst, Apart( v0.Think(), v1.Think() ) );
			}
			bool moments = true;
			foreach ( var (src, dst) in new[] { (before.value, restored.value), (before.policy, restored.policy) } )
				for ( int j = 1; j < 3; j++ )
				{
					float[] Sorted( Network p ) => ((float[])p.Pieces( "" )[j].Item2).Where( f => f != 0 ).Order().ToArray();
					moments &= Sorted( src ).SequenceEqual( Sorted( dst ) );
				}
			check( "wider recurrent policy preserves decisions, critic, carry and moments", moments && worst < 1e-5f, $"modulated start {dynamic}, writes {writes} to {add}, max discrepancy {worst:g4}" );
		}
		var combo = KindOf( 32, 16, 8, outputs: 8 );
		combo.Decides = [4, 1, 3];
		int[][] rows = [[0,2],[1,2],[0,3],[1,3],[],[4],[5],[6]];
		var expanded = new Thinker( Ppo.GrowFeedback( student.Keep(), combo, 3, logits: rows ).ForGame() );
		var original = new Thinker( actor ); float err = 0;
		for ( int j = 0; j < 24; j++ )
		{
			Values( 14 ).CopyTo( expanded.Input, 0 ); expanded.Input.CopyTo( original.Input, 0 );
			float[] a = new float[2], b = new float[2], p = new float[4];
			var y = original.Think();
			Scores.ToChances( y.AsSpan( 0, 2 ), a ); Scores.ToChances( y.AsSpan( 2, 2 ), b );
			Scores.ToChances( expanded.Think().AsSpan( 0, 4 ), p );
			for ( int i = 0; i < p.Length; i++ ) err = Math.Max( err, Math.Abs( p[i] - a[i%2]*b[i/2] ) );
		}
		check( "joint scores initially reproduce independent probabilities", err < 1e-6f, $"max discrepancy {err:g4}" );
		bool caught = false;
		try { Ppo.GrowFeedback( student.Keep(), KindOf( 16, 16, 8 ), 88 ); }
		catch ( ArgumentException ) { caught = true; }
		check( "growth rejects a smaller layer", caught, "32 to 16" );
		caught = false;
		try { Ppo.GrowFeedback( new Ppo( KindOf( 32, 16, 8, true, true ), 42 ).Keep(), KindOf( 32, 16, 8 ), 5 ); }
		catch ( ArgumentException ) { caught = true; }
		check( "growth cannot drop modulated writes", caught, "same hidden dimensions" );

		var feed = new Ppo( new Kind { Sees = [14], Decides = combo.Decides, Hidden = [32, 16], Rules = "r", Name = "instant" }, 750 );
		bool protectedValue = false;
		try { Ppo.GrowFeedback( feed.Keep(), combo, 13 ); }
		catch ( ArgumentException ) { protectedValue = true; }
		var upgraded = Ppo.GrowFeedback( feed.Keep(), combo, 13, freshValue: true );
		var sourceHead = new Thinker( feed.ForGame() ); var newHead = new Thinker( upgraded.ForGame() );
		var extra = Ppo.GrowFeedback( student.Keep(), KindOf( 64, 32, 8 ), 427, encoder: feed.ForGame() );
		var parallel = new Thinker( extra.ForGame() );
		var retained = new Thinker( student.ForGame() );
		double peak = 0, mismatch = 0;
		for ( int t = 0; t < 48; t++ )
		{
			Values( 14 ).CopyTo( sourceHead.Input, 0 );
			foreach ( var destination in new[] { newHead, parallel, retained } ) sourceHead.Input.CopyTo( destination.Input, 0 );
			peak = Math.Max( peak, Apart( sourceHead.Think(), newHead.Think() ) );
			mismatch = Math.Max( mismatch, Apart( parallel.Think(), retained.Think() ) );
			mismatch = Math.Max( mismatch, Apart( parallel.OnItsMind[16..32], sourceHead.OnItsMind ) );
		}
		check( "adding memory preserves a feedforward policy and starts a fresh critic only when requested",
			protectedValue && peak < 1e-6f && newHead.Remembered.Any( x => Math.Abs( x ) > 1e-6f ) && upgraded.Notes.ContainsKey( "fresh value" ), $"max error {peak:g4}" );
		check( "growing with additional features reproduces both hidden features and original outputs", mismatch < 1e-6f, $"max error {mismatch:g4}" );

		var attention = new NeuralNet( Attention.Read( 7, 4, 12, 15, 8, 6, 4 ), rng );
		var query = new Thinker( attention );
		Values( query.Input.Length ).CopyTo( query.Input, 0 );
		var scores = query.Think().ToArray();
		query.Input[9] += 5;
		bool reacts = !query.Think().SequenceEqual( scores );
		check( "history affects nonrecurrent attention", reacts && attention.Remembers == 0 && attention.Layers.Length == 5,
			$"stored activations {attention.Remembers}, learned layers {attention.Layers.Length}" );
	}
}
