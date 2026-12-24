using System;
using System.Linq;
using UnityEngine;

// A continuous take keeps the same binding root and blendshape curves on desktop and Web.
public sealed class ForgePerformance : ScriptableObject
{
    public GameObject prefab;
    public AnimationClip clip;
    public string binding, socket, weapon;
    public string sourceSha256;

    public sealed class Actor
    {
        public readonly GameObject model, root;
        public readonly Transform pelvis, hand, head, prop;
        public readonly Transform[] fingers;
        readonly MeshRenderer[] presentation;
        readonly Quaternion[] fingerRest;
        public readonly Quaternion gripBasis;
        public readonly AnimationClip clip;
        public readonly SkinnedMeshRenderer[] hands;
        public static readonly string[] DigitNames = { "thumb", "index", "middle", "ring", "little" };
        readonly OpeningGroup[] openings;
        readonly Quaternion initialTravel;
        readonly float stageHeight;
        public readonly float height;
        public readonly float bodyYaw;
        public readonly int side;
        public readonly Vector3 heldOffset;
        public readonly Vector2 handCamera;
        readonly System.Collections.Generic.List<Vector3> extent = new();

        public Vector3 BodyCenter
        {
            get
            {
                var p = pelvis.position;
                // Track motion across the floor, leaving jump and stance height
                // visible in world space instead of moving with the pelvis.
                p.y = stageHeight;
                return p;
            }
        }

        public float Heading
        {
            get
            {
                // The parent supplies travel yaw. Local hip and chest turns
                // remain visible and do not drag the camera back and forth.
                if (!pelvis.parent) return 0;
                var heading = pelvis.parent.rotation * Quaternion.Inverse(initialTravel) * Vector3.forward;
                return Mathf.Atan2(heading.x, heading.z) * Mathf.Rad2Deg;
            }
        }

        public Actor(ForgePerformance take)
        {
            clip = take.clip;
            model = Instantiate(take.prefab);
            root = string.IsNullOrEmpty(take.binding) ? model : model.transform.Find(take.binding).gameObject;
            foreach (var animator in model.GetComponentsInChildren<Animator>(true)) animator.enabled = false;
            foreach (var legacy in model.GetComponentsInChildren<Animation>(true)) legacy.enabled = false;
            var skins = model.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            foreach (var skin in skins) skin.updateWhenOffscreen = true;
            hands = skins.Where(s => Enumerable.Range(0, s.sharedMesh.blendShapeCount).Any(
                i => IsFinger(s.sharedMesh.GetBlendShapeName(i)))).ToArray();
            openings = hands.Select(s => new OpeningGroup(s)).ToArray();
            var nodes = model.GetComponentsInChildren<Transform>(true);
            // Restrict stage visibility to the named rack. Never cull the
            // performer, the weapon or any skinned surface based on height.
            presentation = nodes.Where(n => n.name == "presentation_rack")
                .SelectMany(n => n.GetComponentsInChildren<MeshRenderer>(true)).ToArray();
            Transform Find(string name) => nodes.First(t => t.name == name);
            pelvis = Find("pelvis");
            hand = Find(take.socket);
            fingers = hand.GetComponentsInChildren<Transform>(true)
                .Where(t => t.name.StartsWith("finger_", StringComparison.Ordinal))
                .OrderBy(t => t.name, StringComparer.Ordinal).ToArray();
            prop = Find(take.weapon);
            head = Find("head");
            side = take.socket == "hand_l" ? -1 : 1;
            Sample(0);
            initialTravel = pelvis.parent ? pelvis.parent.rotation : Quaternion.identity;
            stageHeight = pelvis.position.y;
            fingerRest = fingers.Select(t => t.localRotation).ToArray();
            height = Mathf.Max(.1f, Vector3.Distance(head.position, pelvis.position)
                + Vector3.Distance(pelvis.position, .5f * (Find("foot_l").position + Find("foot_r").position)));
            (heldOffset, handCamera, gripBasis, bodyYaw) = MeasureGrip();
            Sample(0);
        }

        // Pick a single world camera across the take. Maximise projected palm area
        // while staying outside the arm and avoiding an end-on view of the shaft.
        (Vector3, Vector2, Quaternion, float) MeasureGrip()
        {
            var poses = new Quaternion[1 + Mathf.Max(1, Mathf.CeilToInt(clip.length * 24))];
            var offset = SocketOffset();
            var basis = hand.rotation;
            var shaft = hand.InverseTransformDirection(prop.up);
            var parts = prop.GetComponentsInChildren<MeshFilter>();
            var feet = model.GetComponentsInChildren<Transform>(true)
                .Where(t => t.name == "foot_l" || t.name == "foot_r").ToArray();
            float yawNow = 0, low = 0, high = 0;
            float tightest = float.PositiveInfinity;
            for (int i = 0; i < poses.Length; i++)
            {
                Sample(clip.length * i / (poses.Length - 1));
                var center = BodyCenter;
                yawNow += Mathf.DeltaAngle(yawNow, Heading);
                low = Mathf.Min(low, yawNow);
                high = Mathf.Max(high, yawNow);
                extent.Add(head.position - center + Vector3.up * height * .15f);
                foreach (var foot in feet)
                    extent.Add(new Vector3(foot.position.x, 0, foot.position.z) - center);
                foreach (var part in parts)
                {
                    var box = part.sharedMesh.bounds;
                    var matrix = part.transform.localToWorldMatrix;
                    for (int j = 0; j < 8; j++)
                    {
                        var v = new Vector3((j & 1) == 0 ? box.min.x : box.max.x,
                            (j & 2) == 0 ? box.min.y : box.max.y, (j & 4) == 0 ? box.min.z : box.max.z);
                        extent.Add(matrix.MultiplyPoint3x4(v) - center);
                    }
                }
                poses[i] = hand.rotation;
                float value = FingerOpening();
                if (value >= tightest) continue;
                tightest = value;
                basis = hand.rotation;
                offset = SocketOffset();
                shaft = hand.InverseTransformDirection(prop.up);
            }
            Vector3 normal = Vector3.Cross(offset, shaft).normalized;
            Vector2 best = Vector2.zero;
            float score = float.NegativeInfinity;
            for (int yaw = 25; yaw <= 110; yaw += 5)
            for (int pitch = -25; pitch <= 20; pitch += 5)
            {
                var eye = Quaternion.Euler(-pitch, side * yaw, 0) * Vector3.forward;
                float cost = 0;
                foreach (var pose in poses)
                    cost += Mathf.Abs(Vector3.Dot(eye, pose * normal)) - Mathf.Abs(Vector3.Dot(eye, pose * shaft));
                if (cost > score)
                {
                    best = new Vector2(side * yaw, pitch);
                    score = cost;
                }
            }
            // A fixed shot reveals the turn. Bias the angle toward the
            // equipped side only as far as the full range of travel permits.
            const float threeQuarter = 51;
            float body = (low + high) / 2 + side * Mathf.Max(0, threeQuarter - (high - low) / 2);
            return (offset, best, basis, body);
        }

        // One projected envelope for the whole take keeps the sword tip in view
        // through the wind-up and the drop, without zooming on individual frames.
        public Bounds Shot(Quaternion camera)
        {
            var inverse = Quaternion.Inverse(camera);
            var frame = new Bounds(Vector3.zero, new Vector3(1, 1.36f, 0) * height);
            foreach (var point in extent) frame.Encapsulate(inverse * point);
            return frame;
        }

        public void Sample(float seconds)
        {
            clip.SampleAnimation(root, Mathf.Clamp(seconds, 0, clip.length));
            // A level or below-floor inspection can see through the underside
            // of the stage. Suppress only fully retracted presentation props.
            foreach (var part in presentation)
                part.forceRenderingOff = part.bounds.max.y <= 0;
        }

        // Local rotation from the first pose. A moving wrist alone contributes no bend.
        public void Flexion(float[] values, int start = 0)
        {
            for (int i = 0; i < fingers.Length; i++)
            {
                Quaternion q = Quaternion.Inverse(fingerRest[i]) * fingers[i].localRotation;
                float s = Mathf.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
                values[start + i] = 2 * Mathf.Rad2Deg * Mathf.Atan2(s, Mathf.Abs(q.w));
            }
        }

        // A digit either has its own targets or shares the "open" group.
        // Numeric target suffixes encode levels independently of mesh order.
        static int Group(string name, out int level)
        {
            level = 0;
            int sep = name.LastIndexOf('_');
            if (sep < 1 || !int.TryParse(name.Substring(sep + 1), out level) || level < 1) return -1;
            string label = name.Substring(0, sep);
            return label == "open" ? DigitNames.Length : Array.IndexOf(DigitNames, label);
        }

        public static bool IsFinger(string name) => Group(name, out _) >= 0;

        sealed class OpeningGroup
        {
            readonly SkinnedMeshRenderer renderer;
            readonly (int channel, int group, float scale)[] targets;
            readonly bool[] independent = new bool[DigitNames.Length];
            readonly float[] value = new float[DigitNames.Length + 1];

            public OpeningGroup(SkinnedMeshRenderer source)
            {
                renderer = source;
                var mesh = source.sharedMesh;
                var all = new System.Collections.Generic.List<(int channel, int group, int level, float full)>();
                for (int i = 0; i < mesh.blendShapeCount; i++)
                {
                    int group = Group(mesh.GetBlendShapeName(i), out int level);
                    if (group < 0) continue;
                    float full = mesh.GetBlendShapeFrameWeight(i, mesh.GetBlendShapeFrameCount(i) - 1);
                    if (!(full > 0) || !float.IsFinite(full)) throw new InvalidOperationException("Missing finger target weight.");
                    if (group < DigitNames.Length) independent[group] = true;
                    all.Add((i, group, level, full));
                }
                var totals = new int[value.Length];
                foreach (var group in all.GroupBy(t => t.group))
                {
                    totals[group.Key] = group.Count();
                    if (!group.Select(t => t.level).OrderBy(k => k).SequenceEqual(Enumerable.Range(1, totals[group.Key])))
                        throw new InvalidOperationException("Missing or duplicated digit levels.");
                }
                if (totals[DigitNames.Length] == 0 && independent.Any(x => !x))
                    throw new InvalidOperationException("Missing shared digit levels.");
                targets = all.Select(t => (t.channel, t.group, t.level / (t.full * totals[t.group]))).ToArray();
            }

            public float Measure(float[] values, int start)
            {
                Array.Clear(value, 0, value.Length);
                foreach (var t in targets)
                    value[t.group] += renderer.GetBlendShapeWeight(t.channel) * t.scale;
                float sum = 0;
                for (int d = 0; d < DigitNames.Length; d++)
                {
                    float opening = value[independent[d] ? d : DigitNames.Length];
                    if (values != null) values[start + d] = Mathf.Max(values[start + d], opening);
                    sum += opening;
                }
                return sum / DigitNames.Length;
            }
        }

        public float FingerOpening(float[] values = null, int start = 0)
        {
            if (values != null) Array.Clear(values, start, DigitNames.Length);
            float mean = 0;
            foreach (var group in openings) mean = Mathf.Max(mean, group.Measure(values, start));
            return mean;
        }

        public Vector3 SocketOffset() => hand.InverseTransformPoint(prop.position);
    }
}
