// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/coarse_to_fine.rs (f4d9086); see NOTICE.
//! Two-pass reconstruction. Coarse geometry guides pair selection; fine feature IDs are rebuilt.
use crate::{mapper, matching, model::Model, scene::Scene};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// How the fine pass chooses its pairs from the coarse model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Planner {
    /// Every pair inside 4 x the mean capture step (`plan`), plus every coarse-verified pair.
    #[default]
    Radius4,
    /// Per-camera coverage (`plan_coverage`): each camera adds partners until its coarse points
    /// are seen from good triangulation angles, plus adjacent frames and loop-closure revisits.
    Coverage,
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Plan { pub policy: String, pub mean_step: f64, pub radius: f64, pub pairs:Vec<[u32;2]>, pub rows:Vec<serde_json::Value> }

pub(crate) fn coverage_accepted(scene:&Scene, model:&Model)->bool {
    let expected:BTreeSet<_>=scene.frames.iter().map(|f|f.id).collect();
    !expected.is_empty() && expected.len()==scene.frames.len()
        && model.poses.keys().all(|id|expected.contains(id))
        && (model.poses.len() as u128)*100 >= (expected.len() as u128)*95
}
/// New (not coarse-verified) fine pairs each camera may request, ranked by coarse covisibility.
/// Bounds dual-fisheye fine pairs to O(N) when a capture revisits the same area many times.
const COVISIBLE_PER_CAMERA:usize=12;
const COVISIBLE_POLICY:&str="sphere-radius4-mean-step-covisible-k12-v1";
/// Match every unordered pair inside a 3D sphere, independent of capture-time gap.
/// With `covisible`, dual-fisheye radius pairs are kept only when the coarse pass verified
/// them or either camera ranks them among its top covisible (shared coarse point) neighbors.
/// `min_shared > 0` adds a covisibility floor for unverified pairs on every camera model: on
/// field captures it removed 39-57% of the new fine pairs (22-74% of which verified) while
/// keeping ~98% of the ones that did.
/// The capture stream of a frame: its first view's sensor (one per lens of a dual fisheye).
fn stream(f:&crate::scene::Frame)->Option<u32> { f.views.first().map(|v|v.sensor_id) }

/// Frames in capture order, the localized coarse camera centers and the mean capture step.
fn capture_steps<'a>(scene:&'a Scene, coarse:&Model)->Result<(Vec<&'a crate::scene::Frame>,BTreeMap<u32,nalgebra::Vector3<f64>>,f64)> {
    ensure!(coverage_accepted(scene,coarse),
        "coarse model coverage below 95% or contains unknown cameras: {}/{}; capture more overlap between frames",coarse.poses.len(),scene.frames.len());
    let mut frames:Vec<_>=scene.frames.iter().collect();frames.sort_by_key(|f|(f.order,f.id));
    let centers:BTreeMap<_,_>=coarse.poses.iter().map(|(&id,p)|(id,p.center())).collect();
    ensure!(centers.values().all(|c|c.iter().all(|v|v.is_finite())),"nonfinite coarse camera center");
    // Include zero steps in the mean, as in the measured 1K/1K experiment.
    // Missing poses do not create an artificial long step across the gap.
    // Independent per-lens streams (e.g. dual fisheye) are ordered one after another; the
    // jump between the end of one stream and the start of the next is not a capture step.
    let per_lens=scene.sensors.iter().any(|s|s.model=="OPENCV_FISHEYE");
    let steps:Vec<_>=frames.windows(2).filter(|w|!per_lens || stream(w[0])==stream(w[1]))
        .filter_map(|w|Some((centers.get(&w[0].id)?-centers.get(&w[1].id)?).norm())).collect();
    let mean_step=steps.iter().sum::<f64>()/steps.len() as f64;
    ensure!(mean_step.is_finite() && mean_step>0.,"coarse cameras have no usable mean capture step");
    Ok((frames,centers,mean_step))
}

/// The <=5% unlocalized cameras have no center: keep only their retrieval and adjacent recovery links.
fn add_unlocalized(frames:&[&crate::scene::Frame], centers:&BTreeMap<u32,nalgebra::Vector3<f64>>, candidates:&[matching::Pair], selected:&mut BTreeMap<[u32;2],serde_json::Value>)->Result<()> {
    let known:BTreeSet<_>=frames.iter().map(|f|f.id).collect();
    for p in candidates {
        ensure!(p.a<p.b && known.contains(&p.a) && known.contains(&p.b),"invalid coarse candidate pair");
        if !centers.contains_key(&p.a) || !centers.contains_key(&p.b) {
            selected.insert([p.a,p.b],serde_json::json!({"pair":[p.a,p.b],"reason":"unlocalized_retrieval"}));
        }
    }
    for w in frames.windows(2) {
        let a=w[0].id.min(w[1].id);let b=w[0].id.max(w[1].id);
        if !centers.contains_key(&a) || !centers.contains_key(&b) {
            selected.entry([a,b]).or_insert_with(||serde_json::json!({"pair":[a,b],"reason":"unlocalized_adjacent"}));
        }
    }
    Ok(())
}

pub fn plan(scene:&Scene, coarse:&Model, candidates:&[matching::Pair], covisible:bool, min_shared:usize)->Result<Plan> {
    let (frames,centers,mean_step)=capture_steps(scene,coarse)?;
    let per_lens=scene.sensors.iter().any(|s|s.model=="OPENCV_FISHEYE");
    let radius=4.*mean_step;
    let mut selected=BTreeMap::new();
    let ids:Vec<_>=centers.keys().copied().collect();
    let covisible=covisible && per_lens;
    let verified:BTreeSet<_>=candidates.iter().filter(|p|p.verification.label=="valid_translation").map(|p|[p.a,p.b]).collect();
    let mut shared=BTreeMap::<[u32;2],usize>::new();
    if covisible || min_shared>0 {for point in &coarse.points {
        let bodies:Vec<_>=point.observations.iter().map(|o|o.body).collect::<BTreeSet<_>>().into_iter().collect();
        for (i,&a) in bodies.iter().enumerate() {for &b in &bodies[i+1..] {*shared.entry([a,b]).or_default()+=1;}}
    }}
    let mut ranked=BTreeMap::<u32,Vec<[u32;2]>>::new();
    let mut in_radius=0usize;
    // ponytail: bounded quadratic distance scan, no dense NxN allocation; spatial index if MAX_BODIES grows.
    for (i,&a) in ids.iter().enumerate() {for &b in &ids[i+1..] {
        let distance=(centers[&a]-centers[&b]).norm();
        if distance>radius {continue;}
        in_radius+=1;
        let common=shared.get(&[a,b]).copied().unwrap_or(0);
        if covisible && !verified.contains(&[a,b]) {
            if common>=min_shared.max(1) {ranked.entry(a).or_default().push([a,b]);ranked.entry(b).or_default().push([a,b]);}
            continue;
        }
        if min_shared>0 && !verified.contains(&[a,b]) {
            if common>=min_shared {selected.insert([a,b],serde_json::json!({"pair":[a,b],"reason":"radius4_shared","shared_points":common,"distance":distance}));}
            continue;
        }
        selected.insert([a,b],serde_json::json!({"pair":[a,b],"reason":"radius4","distance":distance}));
    }}
    for list in ranked.values_mut() {
        list.sort_by_key(|p|(std::cmp::Reverse(shared[p]),*p));
        for p in list.iter().take(COVISIBLE_PER_CAMERA) {
            selected.entry(*p).or_insert_with(||serde_json::json!({"pair":p,"reason":"radius4_covisible","shared_points":shared[p],"distance":(centers[&p[0]]-centers[&p[1]]).norm()}));
        }
    }
    let skipped=in_radius-selected.len();
    add_unlocalized(&frames,&centers,candidates,&mut selected)?;
    ensure!(!selected.is_empty(),"empty radius graph");
    let policy=match (covisible,min_shared) {
        (true,0)=>COVISIBLE_POLICY.to_string(),
        (true,n)=>format!("sphere-radius4-mean-step-covisible-k12-shared{n}-v1"),
        (false,0)=>"sphere-radius4-mean-step-v1".to_string(),
        (false,n)=>format!("sphere-radius4-mean-step-shared{n}-v1"),
    };
    eprintln!("{}",serde_json::json!({"stage":"coarse_radius_plan","policy":policy,"covisible_skipped":skipped,"registered":centers.len(),"requested":frames.len(),"mean_step":mean_step,"radius":radius,"pairs":selected.len(),"missing":frames.iter().filter(|f|!centers.contains_key(&f.id)).map(|f|f.id).collect::<Vec<_>>()}));
    Ok(Plan{policy,mean_step,radius,pairs:selected.keys().copied().collect(),rows:selected.into_values().collect()})
}

/// Good-angle partners wanted per coarse point of a camera.
const COVERAGE_TARGET:f32=3.;
/// A camera stops adding partners once the best one adds less than this share of its points.
const COVERAGE_MIN_GAIN:f32=0.02;
const COVERAGE_MIN_PARTNERS:usize=2;
const COVERAGE_MAX_PARTNERS:usize=10;
/// Candidates share at least this many coarse points with the camera.
const COVERAGE_MIN_SHARED:usize=10;
/// Loop closures: the best revisits (most shared points) of each camera.
const REVISITS_PER_CAMERA:usize=2;
const REVISIT_MIN_SHARED:usize=30;
/// A revisit is further apart in capture time than this (frames within a stream; across
/// synchronized streams, e.g. the two lenses of a dual fisheye, the lenses look apart anyway).
const REVISIT_SAME_STREAM_GAP:usize=16;
const REVISIT_CROSS_STREAM_GAP:usize=8;
const COVERAGE_PLAN_POLICY:&str="coverage-t3-g002-k2-10-rev2-v1";

/// Triangulation-angle weight: nothing below 1.5 deg, full from 5 to 40 deg, then tapering to
/// 0.3 at 72 deg and beyond (wide angles still triangulate but match less reliably).
fn angle_weight(degrees:f64)->f32 {
    let ramp=((degrees-1.5)/3.5).clamp(0.,1.);
    let taper=if degrees>40. {(1.-(degrees-40.)/40.).clamp(0.3,1.)} else {1.};
    (ramp*taper) as f32
}

/// Per-camera coverage plan. Each localized camera keeps its adjacent frames, then greedily adds
/// the partner that most raises the good-angle coverage of its coarse points (each point counts
/// until `COVERAGE_TARGET` weighted partners see it), stopping at `COVERAGE_MAX_PARTNERS` or when
/// the best partner adds less than `COVERAGE_MIN_GAIN` of its points. Its best loop-closure
/// revisits are always kept. Well-covered cameras get few pairs; poorly covered ones get more.
/// Measured offline on two dual-fisheye captures: 22% and 43% fewer fine pairs than the radius
/// plan plus retained coarse pairs, at 98% of their good-angle coverage and as many loop links.
pub fn plan_coverage(scene:&Scene, coarse:&Model, candidates:&[matching::Pair])->Result<Plan> {
    use rayon::prelude::*;
    let (frames,centers,mean_step)=capture_steps(scene,coarse)?;
    // Localized cameras in capture order; rank = position within the camera's own stream.
    let ids:Vec<u32>=frames.iter().filter(|f|centers.contains_key(&f.id)).map(|f|f.id).collect();
    let index:BTreeMap<u32,usize>=ids.iter().enumerate().map(|(i,&id)|(id,i)).collect();
    let mut streams=BTreeMap::<Option<u32>,Vec<usize>>::new();
    for f in &frames { if let Some(&i)=index.get(&f.id) {streams.entry(stream(f)).or_default().push(i);} }
    let mut rank=vec![0usize;ids.len()];let mut lane=vec![None;ids.len()];
    let mut adjacent=BTreeSet::new();
    for (s,members) in &streams {
        for (r,&i) in members.iter().enumerate() {rank[i]=r;lane[i]=*s;}
        for w in members.windows(2) {adjacent.insert([ids[w[0]].min(ids[w[1]]),ids[w[0]].max(ids[w[1]])]);}
    }
    let center:Vec<_>=ids.iter().map(|id|centers[id]).collect();
    let mut seen=vec![Vec::<u32>::new();ids.len()];
    for (p,point) in coarse.points.iter().enumerate() {
        for o in &point.observations {if let Some(&i)=index.get(&o.body) {seen[i].push(p as u32);}}
    }
    let choose=|i:usize|->Vec<(usize,&'static str,f64)> {
        let mut shared=BTreeMap::<usize,usize>::new();
        for &p in &seen[i] {for o in &coarse.points[p as usize].observations {
            if let Some(&j)=index.get(&o.body) && j!=i {*shared.entry(j).or_default()+=1;}
        }}
        let partners:Vec<usize>=shared.iter().filter(|e|*e.1>=COVERAGE_MIN_SHARED).map(|e|*e.0).collect();
        let slot:BTreeMap<usize,usize>=partners.iter().enumerate().map(|(s,&j)|(j,s)).collect();
        // terms[s]: (point position in seen[i], angle weight) for every point partner s also sees.
        let mut terms=vec![Vec::<(u32,f32)>::new();partners.len()];
        for (k,&p) in seen[i].iter().enumerate() {
            let point=&coarse.points[p as usize];
            let a=point.xyz-center[i];let na=a.norm();
            for o in &point.observations {
                let Some(&s)=index.get(&o.body).and_then(|j|slot.get(j)) else {continue};
                let b=point.xyz-center[partners[s]];
                let cos=(a.dot(&b)/(na*b.norm()).max(1e-12)).clamp(-1.,1.);
                let w=angle_weight(cos.acos().to_degrees());
                if w>0. {terms[s].push((k as u32,w));}
            }
        }
        let mut cover=vec![0f32;seen[i].len()];
        let mut taken=vec![false;partners.len()];
        let mut out=Vec::new();
        // Adjacent frames anchor the chain whether or not they share enough coarse points.
        for (&j,&s) in &slot {
            if lane[j]==lane[i] && rank[j].abs_diff(rank[i])==1 {
                for &(k,w) in &terms[s] {cover[k as usize]+=w;}
                taken[s]=true;
            }
        }
        let mut count=taken.iter().filter(|&&t|t).count();
        while count<COVERAGE_MAX_PARTNERS {
            let mut best:Option<(usize,f32)>=None;
            for (s,t) in terms.iter().enumerate() {
                if taken[s] {continue;}
                let gain:f32=t.iter().map(|&(k,w)|w.min((COVERAGE_TARGET-cover[k as usize]).max(0.))).sum();
                if best.is_none_or(|(_,g)|gain>g) {best=Some((s,gain));}
            }
            let Some((s,gain))=best else {break};
            if count>=COVERAGE_MIN_PARTNERS && gain<COVERAGE_MIN_GAIN*seen[i].len() as f32 {break;}
            if gain<=0. {break;}
            for &(k,w) in &terms[s] {cover[k as usize]+=w;}
            taken[s]=true;count+=1;
            out.push((partners[s],"coverage",gain as f64));
        }
        // Loop closures: the most-shared partners far apart in capture time.
        let mut revisits:Vec<(usize,usize)>=shared.iter().filter(|&(&j,&c)| c>=REVISIT_MIN_SHARED && {
            let gap=rank[j].abs_diff(rank[i]);
            if lane[j]==lane[i] {gap>REVISIT_SAME_STREAM_GAP} else {gap>REVISIT_CROSS_STREAM_GAP}
        }).map(|(&j,&c)|(c,j)).collect();
        revisits.sort_by(|a,b|b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        out.extend(revisits.into_iter().take(REVISITS_PER_CAMERA).map(|(c,j)|(j,"revisit",c as f64)));
        out
    };
    let chosen:Vec<Vec<(usize,&str,f64)>>=(0..ids.len()).into_par_iter().map(choose).collect();
    let mut selected=BTreeMap::new();
    for p in &adjacent {selected.insert(*p,serde_json::json!({"pair":p,"reason":"adjacent"}));}
    let mut reasons=BTreeMap::<&str,usize>::new();
    for (i,list) in chosen.iter().enumerate() {for &(j,reason,score) in list {
        let p=[ids[i].min(ids[j]),ids[i].max(ids[j])];
        selected.entry(p).or_insert_with(||{*reasons.entry(reason).or_default()+=1;
            serde_json::json!({"pair":p,"reason":reason,"score":score,"distance":(center[i]-center[j]).norm()})});
    }}
    add_unlocalized(&frames,&centers,candidates,&mut selected)?;
    ensure!(!selected.is_empty(),"empty coverage graph");
    let mut degree=BTreeMap::<u32,usize>::new();
    for p in selected.keys() {*degree.entry(p[0]).or_default()+=1;*degree.entry(p[1]).or_default()+=1;}
    let mut d:Vec<usize>=degree.values().copied().collect();d.sort_unstable();
    eprintln!("{}",serde_json::json!({"stage":"coarse_coverage_plan","policy":COVERAGE_PLAN_POLICY,"pairs":selected.len(),
        "adjacent":adjacent.len(),"reasons":reasons,"registered":centers.len(),"requested":frames.len(),
        "degree_median":d.get(d.len()/2),"degree_max":d.last(),"mean_step":mean_step}));
    Ok(Plan{policy:COVERAGE_PLAN_POLICY.into(),mean_step,radius:0.,pairs:selected.keys().copied().collect(),rows:selected.into_values().collect()})
}

/// Computes world-to-camera relative pose priors (`a -> b`) from the coarse model for fine-pass
/// pair verification.
pub fn relative_pose_priors(
    model: &Model,
    pairs: &[[u32; 2]],
) -> Result<BTreeMap<[u32; 2], crate::geometry::Pose>> {
    let mut priors = BTreeMap::new();
    for &[a, b] in pairs {
        if let (Some(pa), Some(pb)) = (model.poses.get(&a), model.poses.get(&b))
            && let Some(relative) = crate::geometry::relative_pose(pa, pb)
        {
            priors.insert([a, b], relative);
        }
    }
    Ok(priors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scene(kind:&str)->Scene { Scene{schema_version:1,kind:kind.into(),image_root:PathBuf::new(),mask_root:None,sensors:vec![],frames:vec![],ring_layout:None,ring_pitch_deg:None} }

    #[test]
    fn fine_transfer_retains_verified_links_without_replacing_dense_pairs() {
        let pair=|a,b,label:&str,proposal:&str| matching::Pair{a,b,proposal:proposal.into(),matches:vec![],seed_matches:None,
            verification:crate::geometry::Verification{label:label.into(),reason:String::new(),pose:None,inliers:vec![],trials:0,median_parallax_degrees:0.}};
        let mut fine=vec![pair(1,2,"valid_translation","dense")];
        let count=retain_verified_pairs(&mut fine,vec![pair(1,2,"valid_translation","coarse"),
            pair(2,401,"valid_translation","coarse"),pair(2,401,"valid_translation","duplicate"),pair(3,401,"rejected","coarse")]);
        assert_eq!(count,1);
        assert_eq!(fine.len(),2);
        assert_eq!(fine[0].proposal,"dense");
        assert_eq!((fine[1].a,fine[1].b),(2,401));
    }

    #[test]
    fn radius_is_spatial_unique_and_scale_invariant() {
        use nalgebra::{Vector3,UnitQuaternion};
        let mut s=scene("equirectangular");
        s.frames=(1..=8).map(|id|crate::scene::Frame{id,order:id,views:vec![]}).collect();
        let poses=(1..=8).map(|id|(id,crate::geometry::Pose{rotation:UnitQuaternion::identity(),translation:Vector3::new(-((id-1).min(8-id) as f64),0.,0.)})).collect();
        let mut m=Model{poses,points:vec![],first:1,second:2};
        let p=plan(&s,&m,&[],true,0).unwrap();
        assert!(p.pairs.contains(&[1,8]));assert!(p.pairs.contains(&[1,4]));assert!((p.radius-4.*p.mean_step).abs()<1e-12);
        assert_eq!(p.pairs.len(),p.pairs.iter().collect::<BTreeSet<_>>().len());
        for pose in m.poses.values_mut(){pose.translation=pose.translation*7.+Vector3::new(5.,-3.,9.);}
        let scaled=plan(&s,&m,&[],true,0).unwrap();assert_eq!(p.pairs,scaled.pairs);assert!((scaled.radius-p.radius*7.).abs()<1e-10);
        for pose in m.poses.values_mut(){pose.translation=Vector3::zeros();}
        assert!(plan(&s,&m,&[],true,0).is_err());
    }

    fn fisheye(n:u32)->Scene {
        let mut s=scene("pinhole");
        s.sensors=(1..=2).map(|id|crate::scene::Sensor{id,model:"OPENCV_FISHEYE".into(),width:8,height:8,params:vec![],body_from_sensor_qwxyz: [1.,0.,0.,0.], body_from_sensor_xyz: [0.; 3], known: None}).collect();
        let half=n/2;
        s.frames=(1..=n).map(|id|crate::scene::Frame{id,order:if id<=half {id} else {10000+id},
            views:vec![crate::scene::View{sensor_id:if id<=half {1} else {2},name:String::new(),mask:None}]}).collect();
        s
    }
    fn seen_by(bodies:&[u32])->crate::model::Point {
        crate::model::Point{id:0,xyz:nalgebra::Vector3::zeros(),rgb:[0;3],observations:bodies.iter().map(|&body|crate::model::Observation{body,sensor:1,feature:0,ray:nalgebra::Vector3::z(),pixel:[0.;2]}).collect()}
    }

    #[test]
    fn dual_fisheye_keeps_covisible_or_coarse_verified_pairs() {
        use nalgebra::{Vector3,UnitQuaternion};
        let s=fisheye(6);
        let back=UnitQuaternion::from_axis_angle(&Vector3::y_axis(),std::f64::consts::PI);
        let poses=(1..=6).map(|id|(id,crate::geometry::Pose{rotation:if id<=3 {UnitQuaternion::identity()} else {back},
            translation:-(if id<=3 {UnitQuaternion::identity()} else {back}*Vector3::new(((id-1)%3) as f64,0.,0.))})).collect();
        // Back-to-back [1,4] still shares a point (e.g. indoors); [2,5] shares none.
        let m=Model{poses,points:vec![seen_by(&[1,2,4]),seen_by(&[5,6])],first:1,second:2};
        let p=plan(&s,&m,&[],true,0).unwrap();
        assert_eq!(p.policy,COVISIBLE_POLICY);
        assert!(p.pairs.contains(&[1,2]) && p.pairs.contains(&[1,4]) && p.pairs.contains(&[5,6]) && !p.pairs.contains(&[2,5]));
        assert!(plan(&s,&m,&[],false,0).unwrap().pairs.contains(&[2,5]));
        let verification=crate::geometry::Verification{label:"valid_translation".into(),reason:String::new(),pose:None,inliers:vec![],trials:0,median_parallax_degrees:0.};
        let kept=crate::matching::Pair{seed_matches:None,a:2,b:5,proposal:String::new(),matches:vec![],verification};
        assert!(plan(&s,&m,&[kept],true,0).unwrap().pairs.contains(&[2,5]));
    }

    #[test]
    fn shared_floor_prunes_weak_unverified_pairs_on_every_model() {
        use nalgebra::{Vector3,UnitQuaternion};
        let pose=|x:f64|crate::geometry::Pose{rotation:UnitQuaternion::identity(),translation:-Vector3::new(x,0.,0.)};
        let many=|bodies:&[u32],n:usize|(0..n).map(|_|seen_by(bodies)).collect::<Vec<_>>();
        // Pinhole: [1,2] shares 20 points, [1,3] only 3, [2,3] is coarse-verified with none.
        let mut s=scene("pinhole");
        s.frames=(1..=3).map(|id|crate::scene::Frame{id,order:id,views:vec![]}).collect();
        let mut points=many(&[1,2],20);points.extend(many(&[1,3],3));
        let m=Model{poses:(1..=3).map(|id|(id,pose(id as f64))).collect(),points,first:1,second:2};
        let verification=crate::geometry::Verification{label:"valid_translation".into(),reason:String::new(),pose:None,inliers:vec![],trials:0,median_parallax_degrees:0.};
        let kept=crate::matching::Pair{seed_matches:None,a:2,b:3,proposal:String::new(),matches:vec![],verification};
        let legacy=plan(&s,&m,&[kept.clone()],true,0).unwrap();
        assert_eq!(legacy.pairs,vec![[1,2],[1,3],[2,3]]);
        let floored=plan(&s,&m,&[kept],true,15).unwrap();
        assert_eq!(floored.pairs,vec![[1,2],[2,3]]);
        assert_eq!(floored.policy,"sphere-radius4-mean-step-shared15-v1");
        // Dual fisheye: one shared point no longer earns a covisible slot.
        let f=fisheye(4);
        let m=Model{poses:(1..=4).map(|id|(id,pose(((id-1)%2) as f64))).collect(),points:[many(&[1,2],30),many(&[3,4],2)].concat(),first:1,second:2};
        assert!(plan(&f,&m,&[],true,0).unwrap().pairs.contains(&[3,4]));
        let p=plan(&f,&m,&[],true,15).unwrap();
        assert!(p.pairs.contains(&[1,2]) && !p.pairs.contains(&[3,4]));
        assert_eq!(p.policy,"sphere-radius4-mean-step-covisible-k12-shared15-v1");
    }

    /// 40 cameras around a closed loop (radius 10) looking at a ring of points (radius 14);
    /// a camera sees the points within 6 units, so the first and last frames overlap.
    fn loop_scene()->(Scene,Model) {
        use nalgebra::{Vector3,UnitQuaternion};
        let n=40u32;let mut s=scene("pinhole");
        s.frames=(1..=n).map(|id|crate::scene::Frame{id,order:id,views:vec![crate::scene::View{sensor_id:1,name:String::new(),mask:None}]}).collect();
        let at=|r:f64,t:f64|Vector3::new(r*t.cos(),r*t.sin(),0.);
        let cam:Vec<_>=(0..n).map(|i|at(10.,std::f64::consts::TAU*i as f64/n as f64)).collect();
        let poses=(1..=n).map(|id|(id,crate::geometry::Pose{rotation:UnitQuaternion::identity(),translation:-cam[(id-1) as usize]})).collect();
        let points=(0..400).map(|k|{
            let xyz=at(14.,std::f64::consts::TAU*k as f64/400.);
            let observations=(1..=n).filter(|&id|(cam[(id-1) as usize]-xyz).norm()<6.)
                .map(|body|crate::model::Observation{body,sensor:1,feature:k,ray:Vector3::z(),pixel:[0.;2]}).collect();
            crate::model::Point{id:k as u64,xyz,rgb:[0;3],observations}
        }).collect();
        (s,Model{poses,points,first:1,second:2})
    }

    #[test]
    fn coverage_plan_keeps_the_chain_and_closes_the_loop_with_fewer_pairs() {
        let (s,m)=loop_scene();
        let p=plan_coverage(&s,&m,&[]).unwrap();
        assert_eq!(p.policy,COVERAGE_PLAN_POLICY);
        for id in 1..40 {assert!(p.pairs.contains(&[id,id+1]),"adjacent {id}");}
        // Frames 1 and 40 are adjacent in space but 39 frames apart in time: the loop closes.
        assert!(p.pairs.contains(&[1,40]) && p.pairs.contains(&[2,39]),"loop closed: {:?}",p.pairs);
        // Fewer pairs than every covisible pair, and every camera stays within its budget.
        let mut covisible=BTreeSet::new();
        for point in &m.points {for a in &point.observations {for b in &point.observations {if a.body<b.body {covisible.insert([a.body,b.body]);}}}}
        assert!(p.pairs.len()<covisible.len(),"{} vs {}",p.pairs.len(),covisible.len());
        let mut degree=BTreeMap::<u32,usize>::new();
        for q in &p.pairs {*degree.entry(q[0]).or_default()+=1;*degree.entry(q[1]).or_default()+=1;}
        assert!(degree.values().all(|&d|d>=2));
        assert_eq!(plan_coverage(&s,&m,&[]).unwrap().pairs,p.pairs,"deterministic");
    }

    #[test]
    fn coverage_angle_weight_ignores_tiny_baselines_and_tapers_wide_ones() {
        assert_eq!(angle_weight(1.0),0.);
        assert!((angle_weight(3.25)-0.5).abs()<1e-6);
        assert_eq!(angle_weight(20.),1.);
        assert!((angle_weight(60.)-0.5).abs()<1e-6);
        assert!((angle_weight(120.)-0.3).abs()<1e-6);
    }

    #[test]
    fn weak_cameras_get_their_coarse_links_back() {
        let pair=|a,b,label:&str|matching::Pair{a,b,proposal:String::new(),matches:vec![],seed_matches:None,
            verification:crate::geometry::Verification{label:label.into(),reason:String::new(),pose:None,inliers:vec![],trials:0,median_parallax_degrees:0.}};
        // Camera 1 has four verified fine pairs; camera 9 only one.
        let mut fine=vec![pair(1,2,"valid_translation"),pair(1,3,"valid_translation"),pair(1,4,"valid_translation"),
            pair(1,5,"valid_translation"),pair(8,9,"valid_translation")];
        let added=retain_for_weak_cameras(&mut fine,vec![pair(1,6,"valid_translation"),pair(7,9,"valid_translation"),
            pair(3,9,"rejected"),pair(8,9,"valid_translation")]);
        assert_eq!(added,2,"[1,6] via weak 6, [7,9] via weak 9; rejected and duplicate pairs stay out");
        assert!(fine.iter().any(|p|(p.a,p.b)==(7,9)) && !fine.iter().any(|p|(p.a,p.b)==(3,9)));
    }

    #[test]
    fn covisible_cap_bounds_revisited_area() {
        use nalgebra::{Vector3,UnitQuaternion};
        // 60 cameras over 6 positions: every pair is inside the radius and covisible.
        let n=60;let s=fisheye(n);
        let poses=(1..=n).map(|id|(id,crate::geometry::Pose{rotation:UnitQuaternion::identity(),translation:-Vector3::new((id%6) as f64,0.,0.)})).collect();
        let m=Model{poses,points:vec![seen_by(&(1..=n).collect::<Vec<_>>())],first:1,second:2};
        let all=plan(&s,&m,&[],false,0).unwrap().pairs.len();
        let capped=plan(&s,&m,&[],true,0).unwrap();
        assert_eq!(all,(n*(n-1)/2) as usize);
        let mut degree=BTreeMap::<u32,usize>::new();
        for p in &capped.pairs {*degree.entry(p[0]).or_default()+=1;*degree.entry(p[1]).or_default()+=1;}
        assert!(capped.pairs.len()<=n as usize*COVISIBLE_PER_CAMERA && capped.pairs.len()<all);
        assert!(degree.values().all(|&d|d>=COVISIBLE_PER_CAMERA));
    }
}

/// Cameras with fewer verified fine pairs than this get their verified coarse pairs back.
const WEAK_CAMERA_PAIRS:usize=4;
fn retain_for_weak_cameras(pairs:&mut Vec<matching::Pair>,coarse:Vec<matching::Pair>)->usize {
    let mut verified=BTreeMap::<u32,usize>::new();
    for p in pairs.iter().filter(|p|p.verification.label=="valid_translation") {
        *verified.entry(p.a).or_default()+=1;*verified.entry(p.b).or_default()+=1;
    }
    let weak=|id:u32|verified.get(&id).copied().unwrap_or(0)<WEAK_CAMERA_PAIRS;
    let mut known:BTreeSet<_>=pairs.iter().map(|p|[p.a,p.b]).collect();
    let before=pairs.len();
    pairs.extend(coarse.into_iter().filter(|p|p.verification.label=="valid_translation" && (weak(p.a) || weak(p.b)) && known.insert([p.a,p.b])));
    pairs.len()-before
}
fn retain_verified_pairs(pairs:&mut Vec<matching::Pair>,coarse:Vec<matching::Pair>)->usize {
    let mut known:BTreeSet<_>=pairs.iter().map(|p|[p.a,p.b]).collect();
    let before=pairs.len();
    pairs.extend(coarse.into_iter().filter(|p|p.verification.label=="valid_translation" && known.insert([p.a,p.b])));
    pairs.len()-before
}

/// What the fine pass did, for the statistics.
#[derive(Debug, Serialize)]
pub struct FineReport {
    /// Coarse pairs outside the fine plan that kept their place in the graph.
    pub retained_coarse_pairs: usize,
    /// Pairs that went into mapping, after the pair-graph filter.
    pub pairs: usize,
    pub pair_graph: serde_json::Value,
    pub mapping: mapper::Report,
}

/// Fine pass: maps `pairs` (the fine plan's, dense ones included once they exist) starting from
/// the coarse poses. `scene` is the input camera, `coarse_scene` the one the coarse pass
/// calibrated. This is the desktop's `run_fine_pairs` without its files.
#[allow(clippy::too_many_arguments)]
pub fn refine<F: crate::features::FeatureView + Clone>(scene:&Scene,coarse_scene:&Scene,data:&BTreeMap<u32,Vec<F>>,mut pairs:Vec<matching::Pair>,coarse_pairs:Vec<matching::Pair>,coarse:&Model,planner:Planner,checkpoint:impl FnMut(&Model,&Scene)->Result<()>)->Result<(Model,Scene,FineReport)> {
    // Both passes share feature IDs. Keep verified coarse links outside the radius so
    // pose transfer cannot disconnect a camera; dense/fine pairs retain precedence.
    // The coverage plan already chose among the coarse-verified pairs, so it only tops up
    // cameras that ended the fine matching with too few verified links.
    let retained=match planner {
        Planner::Radius4=>retain_verified_pairs(&mut pairs,coarse_pairs),
        Planner::Coverage=>retain_for_weak_cameras(&mut pairs,coarse_pairs),
    };
    eprintln!("{}",serde_json::json!({"stage":"coarse_support_pairs","retained":retained,"pairs":pairs.len(),"planner":planner}));
    // Fine and dense pairs were verified with the input calibration, which for an ordinary
    // camera can be a fallback focal 2-3x off. Their relative rotations then disagree with the
    // coarse-calibrated poses and the pair-graph filter below would discard most pairs (two
    // cameras lost on a 187-view phone video). Re-verify in the calibrated ray space, guided by
    // the coarse poses, only to decide which pairs to keep; the matching-stage inlier sets stay
    // (measured: same point count, 3D disjoint-subset error -9% / +3% on two phone videos,
    // whereas adopting the re-verified inliers added ~10 points-% of 2-view points).
    let calibration_changed=crate::focal::ordinary_camera(coarse_scene)
        && serde_json::to_value(&coarse_scene.sensors)?!=serde_json::to_value(&scene.sensors)?;
    let mut calibrated_graph=None;
    if calibration_changed {
        let started=web_time::Instant::now();
        let mut checked=pairs.clone();
        let n=crate::focal::reverify(coarse_scene,data,&mut checked,Some(&coarse.poses),|_|true)?;
        let report=crate::pair_graph::filter(&mut checked,Some(&coarse.poses));
        let keep:BTreeSet<_>=checked.iter().map(|p|[p.a,p.b]).collect();
        pairs.retain(|p|keep.contains(&[p.a,p.b]));
        let value=serde_json::json!({"reverified":n,"kept":pairs.len(),"filter":report,"seconds":started.elapsed().as_secs_f64()});
        eprintln!("{}",serde_json::json!({"stage":"pair_graph_filter","pass":"fine","calibrated_rays":true,"detail":value}));
        calibrated_graph=Some(value);
    }
    // The desktop orders pairs by file name. Track merging depends on the order, so keep it.
    pairs.sort_by_cached_key(|p|format!("pair-{}-{}.json",p.a,p.b));
    if coarse_scene.is_rig() {
        let (mut calibrated,data,pairs,stats)=
            crate::dual_fisheye::collapse_to_fisheye_rig_into_with_sensors(scene,data.clone(),pairs,Some(&coarse_scene.sensors))?;
        eprintln!("{}",serde_json::json!({"stage":"fisheye_rig_fine_collapse","stats":stats}));
        let (m,mapping)=mapper::refine_from_poses_calibrated(&mut calibrated,&data,&pairs,coarse,checkpoint)?;
        ensure_coverage(&calibrated,&m)?;
        // Rig pairs carry body-level constraints of their own, so no pair-graph filter.
        return Ok((m,calibrated,FineReport{retained_coarse_pairs:retained,pairs:pairs.len(),pair_graph:serde_json::Value::Null,mapping}));
    }
    // Retained coarse links skip fine verification; drop any that contradict the coarse rotations.
    let pair_graph=match calibrated_graph {
        Some(value)=>value,
        None=>{
            let report=crate::pair_graph::filter(&mut pairs,Some(&coarse.poses));
            let value=serde_json::to_value(&report).unwrap_or_default();
            eprintln!("{}",serde_json::json!({"stage":"pair_graph_filter","pass":"fine","detail":value}));
            value
        }
    };
    let mut calibrated=coarse_scene.clone();
    let (m,report)=mapper::refine_from_poses_calibrated(&mut calibrated,data,&pairs,coarse,checkpoint)?;
    ensure_coverage(&calibrated,&m)?;
    Ok((m,calibrated,FineReport{retained_coarse_pairs:retained,pairs:pairs.len(),pair_graph,mapping:report}))
}

fn ensure_coverage(scene:&Scene,m:&Model)->Result<()> {
    let support = mapper::camera_support(m);
    ensure!(coverage_accepted(scene,m) && m.poses.keys().all(|id|support.get(id).copied().unwrap_or(0)>=mapper::MIN_FINE_SUPPORT),"fine coverage below 95% or support insufficient after bundle adjustment");
    Ok(())
}
