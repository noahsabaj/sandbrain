using System;
using System.Diagnostics;
using System.IO;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Somewhere for the games and the trainer to leave things for each other that's only in memory. A long practice passes
/// terabytes between them, and it's all thrown away within a second, so it shouldn't be wearing out a disk.
/// </summary>
sealed class QuickFolder : IDisposable
{
	readonly string folder, note;
	string device;

	/// <param name="folder">An empty folder to put it in. If it can't be done here, the folder's left as it is.</param>
	/// <param name="note">A file to keep track of it in, so that it can be cleared up if we're cut off.</param>
	public QuickFolder( string folder, string note, int megabytes = 1536 )
	{
		(this.folder, this.note) = (folder, note);
		Directory.CreateDirectory( folder );
		if ( OperatingSystem.IsMacOS() )
		{
			// A disk made of memory. It only takes up as much as is on it
			if ( Run( "hdiutil", "attach", "-nomount", $"ram://{megabytes * 2048L}" ) is not { } said ) return;
			device = said.Split( (char[])null, StringSplitOptions.RemoveEmptyEntries ).FirstOrDefault( w => w.StartsWith( "/dev/disk" ) );
			if ( device is null ) return;
			File.WriteAllText( note, device );
			if ( Run( "newfs_hfs", "-v", "sandbrain", device.Replace( "/dev/disk", "/dev/rdisk" ) ) is null || Run( "mount", "-t", "hfs", "-o", "nobrowse,noatime", device, folder ) is null ) { Dispose(); return; }

			// Where it really is, which isn't what we call it if there's a link on the way
			if ( MountOf( device ) is { } place ) File.WriteAllText( note, $"{device}\n{place}" );
		}
		else if ( OperatingSystem.IsLinux() && Directory.Exists( "/dev/shm" ) )
		{
			device = Directory.CreateDirectory( $"/dev/shm/sandbrain-{Environment.ProcessId}" ).FullName;
			File.WriteAllText( note, device );
			Directory.Delete( folder );
			Directory.CreateSymbolicLink( folder, device );
		}
	}

	QuickFolder( string folder, string note, string device ) => (this.folder, this.note, this.device) = (folder, note, device);

	/// <summary>Clear up after one that was cut off.</summary>
	public static void ClearUp( string folder, string note )
	{
		if ( !File.Exists( note ) ) return;
		var lines = File.ReadAllLines( note );
		var (device, place) = (lines[0], lines.ElementAtOrDefault( 1 ));

		// After a restart, that could be the number of somebody's own disk, or one that another practice is using
		if ( !OperatingSystem.IsMacOS() || IsOurs() ) new QuickFolder( folder, note, device ).Dispose();
		else File.Delete( note );

		bool IsOurs()
		{
			if ( MountOf( device ) is { } now ) return now == place;

			// It might have been cut off before it got as far as being mounted
			var images = (Run( "hdiutil", "info" ) ?? "").Split( "================================================" );
			return images.Any( i => i.Contains( "ram://" ) && i.Split( '\n' ).Any( l => l.Split( '\t', ' ' )[0] == device ) );
		}
	}

	/// <summary>Where a disk is mounted, or null if it isn't.</summary>
	static string MountOf( string device )
	{
		var line = Run( "mount" )?.Split( '\n' ).FirstOrDefault( l => l.StartsWith( device + " on " ) );
		return line?[(device.Length + 4)..line.LastIndexOf( " (" )];
	}

	public void Dispose()
	{
		if ( device is null ) return;
		if ( OperatingSystem.IsMacOS() )
		{
			Run( "umount", "-f", folder );
			Run( "hdiutil", "detach", "-force", device );
		}
		else
		{
			if ( new DirectoryInfo( folder ).LinkTarget is not null ) Directory.Delete( folder );
			if ( Directory.Exists( device ) ) Directory.Delete( device, true );
		}
		device = null;
		File.Delete( note );
		Directory.CreateDirectory( folder );
	}

	/// <summary>Run something, and return what it said, or null if it didn't work.</summary>
	static string Run( string what, params string[] with )
	{
		try
		{
			var start = new ProcessStartInfo( what ) { RedirectStandardOutput = true, RedirectStandardError = true };
			foreach ( var w in with ) start.ArgumentList.Add( w );
			using var process = Process.Start( start );
			var said = process.StandardOutput.ReadToEnd();
			process.WaitForExit();
			return process.ExitCode == 0 ? said : null;
		}
		catch ( Exception e ) when ( e is System.ComponentModel.Win32Exception or IOException ) { return null; }
	}
}
