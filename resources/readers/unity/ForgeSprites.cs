using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

namespace Text2ModelForge
{
    /// <summary>
    /// Reads the sprites.json that Text2Model Forge writes beside the sheets of a figure and makes
    /// what Unity needs from it: sprites cut at every frame with the ground under the figure as
    /// their pivot, one animation clip for each state and one animator controller for each figure.
    /// What a figure is in a game, which states it must have and what plays when one is missing,
    /// stays in the game. The effects of a program that move come in the same file: one sheet
    /// for each effect, with its middle as the pivot, and a state that has the name of the effect.
    ///
    ///     var figures = ForgeSprites.ReadAll("Assets/Art/Units");
    ///     ForgeSprites.Slice(figures, new ForgeSprites.Settings { pixelsPerUnit = 100f });
    ///     ForgeSprites.Animate(figures, figure => "Assets/Animations/" + figure.asset);
    ///
    /// Put the Animator on the object that holds the SpriteRenderer. A build delivers this file
    /// (`reader unity to "PLACE"` in a pack) and replaces it when the manifest changes, so change
    /// it in Text2Model Forge and not in the game.
    /// </summary>
    public static class ForgeSprites
    {
        /// <summary>The sprites.json this reader was written for.</summary>
        public const int Schema = 4;

        /// <summary>The oldest one it still reads. Before 4 a sheet does not say how long its frames last, so each plays for 1 / fps.</summary>
        public const int Oldest = 3;

        [Serializable]
        public sealed class Cell
        {
            // Pixels from the top left corner of the sheet.
            public int x;
            public int y;
            public int width;
            public int height;

            // The ground under the figure, from the corner of the cell. It can lie outside of it.
            public float foot_x;
            public float foot_y;
        }

        [Serializable]
        public sealed class Sheet
        {
            public string sheet;

            // The way the figure faces. Empty for an effect, which faces nowhere.
            public string direction;
            public string file;

            // A second sheet of the same layout that marks what the figure wears. Empty without one.
            public string mask;
            public int frames;
            public float fps;
            public bool loop;

            // How long each frame is shown. An action that plays once has its frames where the figure moves, so a blow
            // gets several short ones. Together they take frames / fps. Empty in a file older than schema 4.
            public float[] seconds;

            // The frame in which a blow lands or an arrow leaves. Negative for an action without one.
            public int contact = -1;
            public int[] size;
            public Cell[] cells;

            // Zero, or the scale of a sheet that has a camera of its own.
            public float pixels_per_metre;

            // Metres from the feet, right and up on the screen: where an arrow leaves, and where
            // the far end of the weapon is when the blow lands.
            public float[] launch_m;
            public float[] tip_m;

            /// <summary>The name of its state: SHEET_DIRECTION, or the sheet alone where there is no direction.</summary>
            public string StateName => string.IsNullOrEmpty(direction) ? sheet : sheet + "_" + direction;

            public float Rate => fps > 0f ? fps : 10f;

            public bool Lands => contact >= 0;

            /// <summary>True when the frames of this sheet do not all last 1 / fps.</summary>
            public bool Paced => seconds != null && frames > 0 && seconds.Length == frames
                && seconds.All(length => length > 0f) && seconds.Any(length => Mathf.Abs(length - (1f / Rate)) > 0.0005f);

            /// <summary>The moment at which a frame appears, in seconds from the start of the sheet.</summary>
            public float StartOf(int frame)
            {
                return Paced ? seconds.Take(frame).Sum() : frame / Rate;
            }

            public float ContactSeconds => StartOf(contact);
        }

        [Serializable]
        public sealed class Figure
        {
            public int schema_version;
            public string asset;
            public string revision;
            public string model_sha256;
            public float pixels_per_metre;

            // Degrees the camera looks down.
            public float elevation;

            // Height of the body without its weapon.
            public float body_m;

            // Empty when the build sent the portrait somewhere else.
            public string portrait;

            // Sheets that a quick look at one action left out.
            public string[] missing;

            // What the forge measured and a person should look at, in sentences: a held thing that the body hides
            // during a blow, a jump between two frames, frames that repeat. Empty in a file older than schema 4.
            public string[] faults;
            public Sheet[] sheets;

            /// <summary>The asset folder that holds sprites.json.</summary>
            [NonSerialized] public string folder;

            /// <summary>
            /// The states of the animator. At first one for each sheet, named SHEET_DIRECTION, or after its effect. A game
            /// may take some out or add one that plays the sheet of another before it calls Animate.
            /// </summary>
            [NonSerialized] public List<State> states;

            /// <summary>The state the animator starts in. The first one when this names none.</summary>
            [NonSerialized] public string first;

            /// <summary>Made by Animate.</summary>
            [NonSerialized] public AnimatorController controller;

            public string PathOf(string file)
            {
                return folder + "/" + file;
            }

            /// <summary>World units for one metre of this figure.</summary>
            public float Metre(Sheet sheet, Settings settings)
            {
                return (sheet != null && sheet.pixels_per_metre > 0f ? sheet.pixels_per_metre : pixels_per_metre) / settings.pixelsPerUnit;
            }

            /// <summary>How high the head stands on the screen, in world units. A raised sword does not count.</summary>
            public float BodyHeight(Settings settings)
            {
                return body_m * Mathf.Cos(elevation * Mathf.Deg2Rad) * Metre(null, settings);
            }

            /// <summary>
            /// Where an arrow or a spell leaves in this sheet, in world units from the feet: the bow,
            /// or else the far end of the weapon. False for a sheet that knows neither.
            /// </summary>
            public bool Launch(Sheet sheet, Settings settings, out Vector2 point)
            {
                var from = sheet.launch_m != null && sheet.launch_m.Length == 2 ? sheet.launch_m : sheet.tip_m;
                var known = from != null && from.Length == 2;
                point = known ? new Vector2(from[0], from[1]) * Metre(sheet, settings) : Vector2.zero;
                return known;
            }
        }

        public sealed class State
        {
            public string name;
            public Sheet sheet;
        }

        /// <summary>How a game wants its sheets imported.</summary>
        public sealed class Settings
        {
            public float pixelsPerUnit = 100f;

            // Sheets are packed to stay inside this size. A smaller limit shrinks them and blurs every frame.
            public int maxTextureSize = 4096;
            public FilterMode filter = FilterMode.Bilinear;
            public TextureImporterCompression compression = TextureImporterCompression.Compressed;

            // The name under which a shader finds the mask of the sprite it draws.
            public string maskName = "_MaskTex";

            // A texture format for a build target, for example "Android" and ASTC_8x8.
            public Dictionary<string, TextureImporterFormat> formats = new Dictionary<string, TextureImporterFormat>();
        }

        /// <summary>Every figure in the folders under <paramref name="root"/> that hold a sprites.json.</summary>
        public static List<Figure> ReadAll(string root)
        {
            var found = new List<Figure>();
            var path = FilePath(root);
            if (!Directory.Exists(path))
            {
                return found;
            }

            foreach (var directory in Directory.GetDirectories(path).OrderBy(name => name, StringComparer.Ordinal))
            {
                if (File.Exists(Path.Combine(directory, "sprites.json")))
                {
                    found.Add(Read(root + "/" + Path.GetFileName(directory)));
                }
            }

            return found;
        }

        /// <summary>The figure in one asset folder. A set of sheets that is not whole is refused.</summary>
        public static Figure Read(string folder)
        {
            var path = folder + "/sprites.json";
            var figure = JsonUtility.FromJson<Figure>(File.ReadAllText(FilePath(path)));
            // Every sheet comes from one model with a known hash, or from the drawings of the effects. A quick look at one action is no figure.
            if (figure == null
                || figure.schema_version < Oldest
                || string.IsNullOrWhiteSpace(figure.model_sha256)
                || figure.sheets == null
                || figure.sheets.Length == 0
                || (figure.missing != null && figure.missing.Length > 0))
            {
                throw new InvalidOperationException(
                    "Refused " + path + ": it is not a whole set of sheets from Text2Model Forge (sprites.json of schema " + Oldest + " or newer). Build it again.");
            }

            figure.folder = folder;
            foreach (var sheet in figure.sheets)
            {
                if (sheet.cells == null || sheet.cells.Length < sheet.frames || sheet.size == null || sheet.size.Length != 2)
                {
                    throw new InvalidOperationException("Refused " + path + ": the sheet " + sheet.file + " does not say where its " + sheet.frames + " frames are.");
                }

                if (!File.Exists(FilePath(figure.PathOf(sheet.file))))
                {
                    throw new InvalidOperationException("Missing sheet: " + figure.PathOf(sheet.file));
                }
            }

            figure.states = figure.sheets.Select(sheet => new State { name = sheet.StateName, sheet = sheet }).ToList();
            return figure;
        }

        /// <summary>
        /// Cuts every sheet into its frames. A sheet whose settings already match is left alone, so a
        /// second run costs nothing. Masks go first, because a sheet refers to its own.
        /// </summary>
        public static void Slice(IReadOnlyList<Figure> figures, Settings settings)
        {
            Together(() =>
            {
                foreach (var figure in figures)
                {
                    foreach (var mask in figure.sheets.Select(sheet => sheet.mask).Where(mask => !string.IsNullOrWhiteSpace(mask)).Distinct())
                    {
                        ImportMask(figure.PathOf(mask), settings);
                    }
                }
            });
            Together(() =>
            {
                foreach (var figure in figures)
                {
                    foreach (var sheet in figure.sheets)
                    {
                        var mask = string.IsNullOrWhiteSpace(sheet.mask) ? null : AssetDatabase.LoadAssetAtPath<Texture2D>(figure.PathOf(sheet.mask));
                        ImportSheet(figure.PathOf(sheet.file), mask, sheet, settings);
                    }
                }
            });
            AssetDatabase.Refresh();
        }

        /// <summary>The frames of a sheet in their order. Call Slice first.</summary>
        public static List<Sprite> SpritesOf(Figure figure, Sheet sheet)
        {
            var path = figure.PathOf(sheet.file);
            var sprites = AssetDatabase
                .LoadAllAssetRepresentationsAtPath(path)
                .OfType<Sprite>()
                .OrderBy(sprite => sprite.name, StringComparer.Ordinal)
                .ToList();
            if (sprites.Count == 0)
            {
                throw new InvalidOperationException("No sliced sprites in " + path);
            }

            return sprites;
        }

        /// <summary>
        /// Writes one clip for each state and one controller for each figure into the folder that
        /// <paramref name="folderOf"/> names, and sets <see cref="Figure.controller"/>. Every clip
        /// that was in that folder goes first, also one of a state the figure no longer has.
        /// </summary>
        public static void Animate(IReadOnlyList<Figure> figures, Func<Figure, string> folderOf)
        {
            var stale = new List<string>();
            foreach (var figure in figures)
            {
                var folder = folderOf(figure);
                EnsureFolder(folder);
                stale.AddRange(Directory.GetFiles(FilePath(folder), "*.anim").Select(file => folder + "/" + Path.GetFileName(file)));
                stale.AddRange(Directory.GetFiles(FilePath(folder), figure.asset + ".controller").Select(file => folder + "/" + Path.GetFileName(file)));
            }

            var kept = new List<string>();
            if (stale.Count > 0 && !AssetDatabase.DeleteAssets(stale.ToArray(), kept))
            {
                throw new InvalidOperationException("Could not replace animation clips: " + string.Join(", ", kept));
            }

            Together(() =>
            {
                foreach (var figure in figures)
                {
                    var sprites = new Dictionary<Sheet, List<Sprite>>();
                    foreach (var state in figure.states)
                    {
                        if (!sprites.TryGetValue(state.sheet, out var frames))
                        {
                            sprites[state.sheet] = frames = SpritesOf(figure, state.sheet);
                        }

                        AssetDatabase.CreateAsset(Clip(state, frames), ClipPath(folderOf(figure), state));
                    }
                }
            });

            Together(() =>
            {
                foreach (var figure in figures)
                {
                    AssetDatabase.CreateAsset(new AnimatorController(), ControllerPath(folderOf(figure), figure));
                }
            });

            // A layer and a state go into the file of their controller, which Unity knows only now.
            foreach (var figure in figures)
            {
                var folder = folderOf(figure);
                figure.controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(ControllerPath(folder, figure));
                figure.controller.AddLayer("Base Layer");
                var machine = figure.controller.layers[0].stateMachine;
                foreach (var wanted in figure.states)
                {
                    var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(ClipPath(folder, wanted));
                    if (clip == null)
                    {
                        throw new InvalidOperationException("Missing animation clip: " + ClipPath(folder, wanted));
                    }

                    var state = machine.AddState(wanted.name);
                    state.motion = clip;
                    if (wanted.name == figure.first)
                    {
                        machine.defaultState = state;
                    }
                }
            }

            AssetDatabase.SaveAssets();
        }

        /// <summary>
        /// The clip of a state: the frames of its sheet, each for the time the sheet gives it, or for 1 / fps
        /// where it gives none.
        /// </summary>
        public static AnimationClip Clip(State state, IReadOnlyList<Sprite> sprites)
        {
            var sheet = state.sheet;
            var count = Mathf.Min(sheet.frames > 0 ? sheet.frames : sprites.Count, sprites.Count);
            // Unity shows the last picture of a clip for one frame of its rate, so that rate says how long the last one stays.
            var paced = sheet.Paced && count == sheet.frames;
            var clip = new AnimationClip { name = state.name, frameRate = paced ? 1f / sheet.seconds[count - 1] : sheet.Rate };
            var keys = new ObjectReferenceKeyframe[count];
            for (var index = 0; index < count; index++)
            {
                keys[index] = new ObjectReferenceKeyframe { time = paced ? sheet.StartOf(index) : index / sheet.Rate, value = sprites[index] };
            }

            AnimationUtility.SetObjectReferenceCurve(clip, EditorCurveBinding.PPtrCurve(string.Empty, typeof(SpriteRenderer), "m_Sprite"), keys);
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = sheet.loop;
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            return clip;
        }

        // The name of the file is the name of the state: Unity names a clip after its file.
        private static string ClipPath(string folder, State state)
        {
            return folder + "/" + state.name + ".anim";
        }

        private static string ControllerPath(string folder, Figure figure)
        {
            return folder + "/" + figure.asset + ".controller";
        }

        private static TextureImporter ImporterOf(string path)
        {
            var importer = AssetImporter.GetAtPath(path) as TextureImporter;
            if (importer == null)
            {
                AssetDatabase.Refresh();
                importer = AssetImporter.GetAtPath(path) as TextureImporter;
            }

            return importer != null ? importer : throw new InvalidOperationException("Missing texture at " + path);
        }

        private static bool FormatsMatch(TextureImporter importer, Settings settings)
        {
            return settings.formats.All(pair => importer.GetPlatformTextureSettings(pair.Key).format == pair.Value);
        }

        private static void ApplyFormats(TextureImporter importer, Settings settings)
        {
            foreach (var pair in settings.formats)
            {
                var platform = importer.GetPlatformTextureSettings(pair.Key);
                platform.overridden = true;
                platform.format = pair.Value;
                platform.maxTextureSize = settings.maxTextureSize;
                importer.SetPlatformTextureSettings(platform);
            }
        }

        // A mask holds shares of a pixel and no colours, so nothing may bend its numbers.
        private static void ImportMask(string path, Settings settings)
        {
            var importer = ImporterOf(path);
            if (importer.textureType == TextureImporterType.Default
                && !importer.sRGBTexture
                && !importer.mipmapEnabled
                && importer.npotScale == TextureImporterNPOTScale.None
                && importer.filterMode == settings.filter
                && importer.textureCompression == settings.compression
                && importer.maxTextureSize == settings.maxTextureSize
                && FormatsMatch(importer, settings))
            {
                return;
            }

            importer.textureType = TextureImporterType.Default;
            importer.sRGBTexture = false;
            importer.alphaSource = TextureImporterAlphaSource.None;
            importer.mipmapEnabled = false;
            importer.npotScale = TextureImporterNPOTScale.None;
            importer.wrapMode = TextureWrapMode.Clamp;
            importer.filterMode = settings.filter;
            importer.textureCompression = settings.compression;
            importer.maxTextureSize = settings.maxTextureSize;
            ApplyFormats(importer, settings);
            importer.SaveAndReimport();
        }

#pragma warning disable CS0618
        private static void ImportSheet(string path, Texture2D mask, Sheet sheet, Settings settings)
        {
            var importer = ImporterOf(path);
            var name = Path.GetFileNameWithoutExtension(path).Replace(" ", "_");
            // Unity counts from the bottom, and a pivot is a share of its cell.
            var sprites = sheet.cells.Select((cell, index) => new SpriteMetaData
            {
                name = string.Format("{0}_{1:0000}", name, index),
                rect = new Rect(cell.x, sheet.size[1] - cell.y - cell.height, cell.width, cell.height),
                alignment = (int)SpriteAlignment.Custom,
                pivot = new Vector2(cell.foot_x / cell.width, 1f - (cell.foot_y / cell.height))
            }).ToArray();

            if (importer.textureType == TextureImporterType.Sprite
                && importer.spriteImportMode == SpriteImportMode.Multiple
                && Mathf.Approximately(importer.spritePixelsPerUnit, settings.pixelsPerUnit)
                && !importer.mipmapEnabled
                && importer.alphaIsTransparency
                && importer.filterMode == settings.filter
                && importer.textureCompression == settings.compression
                && importer.maxTextureSize == settings.maxTextureSize
                && FormatsMatch(importer, settings)
                && importer.secondarySpriteTextures.Length == (mask == null ? 0 : 1)
                && (mask == null || (importer.secondarySpriteTextures[0].texture == mask && importer.secondarySpriteTextures[0].name == settings.maskName))
                && SameLayout(importer.spritesheet, sprites))
            {
                return;
            }

            importer.textureType = TextureImporterType.Sprite;
            importer.spriteImportMode = SpriteImportMode.Multiple;
            importer.spritePixelsPerUnit = settings.pixelsPerUnit;
            importer.mipmapEnabled = false;
            importer.alphaIsTransparency = true;
            importer.filterMode = settings.filter;
            importer.textureCompression = settings.compression;
            importer.maxTextureSize = settings.maxTextureSize;
            ApplyFormats(importer, settings);
            importer.spritesheet = sprites;
            // A sprite renderer hands this to its shader by itself, always the one of the sprite it shows.
            importer.secondarySpriteTextures = mask == null
                ? Array.Empty<SecondarySpriteTexture>()
                : new[] { new SecondarySpriteTexture { name = settings.maskName, texture = mask } };
            importer.SaveAndReimport();
        }

        private static bool SameLayout(SpriteMetaData[] current, SpriteMetaData[] wanted)
        {
            if (current == null || current.Length != wanted.Length)
            {
                return false;
            }

            for (var index = 0; index < wanted.Length; index++)
            {
                if (!string.Equals(current[index].name, wanted[index].name, StringComparison.Ordinal)
                    || current[index].rect != wanted[index].rect
                    || current[index].alignment != wanted[index].alignment
                    || (current[index].pivot - wanted[index].pivot).sqrMagnitude > 0.0000001f)
                {
                    return false;
                }
            }

            return true;
        }
#pragma warning restore CS0618

        /// <summary>
        /// Several changes of assets as one. Every asset that changes on its own costs Unity a refresh of the whole
        /// project. What is made in here can be loaded only when it is over.
        /// </summary>
        public static void Together(Action changes)
        {
            AssetDatabase.StartAssetEditing();
            try
            {
                changes();
            }
            finally
            {
                AssetDatabase.StopAssetEditing();
            }
        }

        private static void EnsureFolder(string folder)
        {
            var parts = folder.Split('/');
            var current = parts[0];
            for (var index = 1; index < parts.Length; index++)
            {
                var next = current + "/" + parts[index];
                if (!AssetDatabase.IsValidFolder(next))
                {
                    AssetDatabase.CreateFolder(current, parts[index]);
                }

                current = next;
            }
        }

        private static string FilePath(string assetPath)
        {
            var project = Path.GetDirectoryName(Application.dataPath);
            return Path.Combine(project ?? string.Empty, assetPath.Replace('/', Path.DirectorySeparatorChar));
        }
    }
}
