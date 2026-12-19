//! Behavior tree implementation for AI

use std::collections::HashMap;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Behavior tree node status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeStatus {
    Success,
    Failure,
    Running,
}

/// Behavior tree node trait
pub trait BehaviorNode: Send + Sync {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus;
    fn reset(&mut self);
    fn name(&self) -> &str;
}

/// Blackboard for sharing data between nodes
#[derive(Debug, Default, Clone)]
pub struct Blackboard {
    data: HashMap<String, BlackboardValue>,
}

#[derive(Debug, Clone)]
pub enum BlackboardValue {
    Bool(bool),
    Int(i32),
    Float(f32),
    String(String),
    Vec3(glam::Vec3),
    EntityId(u64),
}

impl Blackboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_bool(&mut self, key: &str, value: bool) {
        self.data.insert(key.to_string(), BlackboardValue::Bool(value));
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.data.get(key).and_then(|v| match v {
            BlackboardValue::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn set_int(&mut self, key: &str, value: i32) {
        self.data.insert(key.to_string(), BlackboardValue::Int(value));
    }

    pub fn get_int(&self, key: &str) -> Option<i32> {
        self.data.get(key).and_then(|v| match v {
            BlackboardValue::Int(i) => Some(*i),
            _ => None,
        })
    }

    pub fn set_float(&mut self, key: &str, value: f32) {
        self.data.insert(key.to_string(), BlackboardValue::Float(value));
    }

    pub fn get_float(&self, key: &str) -> Option<f32> {
        self.data.get(key).and_then(|v| match v {
            BlackboardValue::Float(f) => Some(*f),
            _ => None,
        })
    }

    pub fn set_vec3(&mut self, key: &str, value: glam::Vec3) {
        self.data.insert(key.to_string(), BlackboardValue::Vec3(value));
    }

    pub fn get_vec3(&self, key: &str) -> Option<glam::Vec3> {
        self.data.get(key).and_then(|v| match v {
            BlackboardValue::Vec3(v) => Some(*v),
            _ => None,
        })
    }

    pub fn set_entity(&mut self, key: &str, value: u64) {
        self.data.insert(key.to_string(), BlackboardValue::EntityId(value));
    }

    pub fn get_entity(&self, key: &str) -> Option<u64> {
        self.data.get(key).and_then(|v| match v {
            BlackboardValue::EntityId(e) => Some(*e),
            _ => None,
        })
    }

    pub fn clear(&mut self) {
        self.data.clear();
    }
}

/// Sequence node - runs children in order, succeeds if all succeed
pub struct SequenceNode {
    name: String,
    children: Vec<Box<dyn BehaviorNode>>,
    current_child: usize,
}

impl SequenceNode {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            children: Vec::new(),
            current_child: 0,
        }
    }

    pub fn with_children(name: &str, children: Vec<Box<dyn BehaviorNode>>) -> Self {
        Self {
            name: name.to_string(),
            children,
            current_child: 0,
        }
    }

    pub fn add_child(&mut self, child: Box<dyn BehaviorNode>) {
        self.children.push(child);
    }
}

impl BehaviorNode for SequenceNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        while self.current_child < self.children.len() {
            let status = self.children[self.current_child].tick(blackboard, dt);

            match status {
                NodeStatus::Running => return NodeStatus::Running,
                NodeStatus::Failure => {
                    self.current_child = 0;
                    return NodeStatus::Failure;
                }
                NodeStatus::Success => {
                    self.current_child += 1;
                }
            }
        }

        self.current_child = 0;
        NodeStatus::Success
    }

    fn reset(&mut self) {
        self.current_child = 0;
        for child in &mut self.children {
            child.reset();
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Selector node - runs children in order, succeeds if any succeeds
pub struct SelectorNode {
    name: String,
    children: Vec<Box<dyn BehaviorNode>>,
    current_child: usize,
}

impl SelectorNode {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            children: Vec::new(),
            current_child: 0,
        }
    }

    pub fn with_children(name: &str, children: Vec<Box<dyn BehaviorNode>>) -> Self {
        Self {
            name: name.to_string(),
            children,
            current_child: 0,
        }
    }

    pub fn add_child(&mut self, child: Box<dyn BehaviorNode>) {
        self.children.push(child);
    }
}

impl BehaviorNode for SelectorNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        while self.current_child < self.children.len() {
            let status = self.children[self.current_child].tick(blackboard, dt);

            match status {
                NodeStatus::Running => return NodeStatus::Running,
                NodeStatus::Success => {
                    self.current_child = 0;
                    return NodeStatus::Success;
                }
                NodeStatus::Failure => {
                    self.current_child += 1;
                }
            }
        }

        self.current_child = 0;
        NodeStatus::Failure
    }

    fn reset(&mut self) {
        self.current_child = 0;
        for child in &mut self.children {
            child.reset();
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Parallel node - runs all children, succeeds based on policy
pub struct ParallelNode {
    name: String,
    children: Vec<Box<dyn BehaviorNode>>,
    success_policy: ParallelPolicy,
    failure_policy: ParallelPolicy,
}

#[derive(Debug, Clone, Copy)]
pub enum ParallelPolicy {
    RequireOne,
    RequireAll,
}

impl ParallelNode {
    pub fn new(name: &str, success_policy: ParallelPolicy, failure_policy: ParallelPolicy) -> Self {
        Self {
            name: name.to_string(),
            children: Vec::new(),
            success_policy,
            failure_policy,
        }
    }

    pub fn add_child(&mut self, child: Box<dyn BehaviorNode>) {
        self.children.push(child);
    }
}

impl BehaviorNode for ParallelNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        let mut success_count = 0;
        let mut failure_count = 0;
        let mut running_count = 0;

        for child in &mut self.children {
            let status = child.tick(blackboard, dt);
            match status {
                NodeStatus::Success => success_count += 1,
                NodeStatus::Failure => failure_count += 1,
                NodeStatus::Running => running_count += 1,
            }
        }

        // Check success policy
        let success = match self.success_policy {
            ParallelPolicy::RequireOne => success_count > 0,
            ParallelPolicy::RequireAll => success_count == self.children.len(),
        };

        // Check failure policy
        let failure = match self.failure_policy {
            ParallelPolicy::RequireOne => failure_count > 0,
            ParallelPolicy::RequireAll => failure_count == self.children.len(),
        };

        if success && !failure {
            NodeStatus::Success
        } else if failure {
            NodeStatus::Failure
        } else {
            NodeStatus::Running
        }
    }

    fn reset(&mut self) {
        for child in &mut self.children {
            child.reset();
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Decorator node - modifies child behavior
pub struct InverterNode {
    name: String,
    child: Box<dyn BehaviorNode>,
}

impl InverterNode {
    pub fn new(name: &str, child: Box<dyn BehaviorNode>) -> Self {
        Self {
            name: name.to_string(),
            child,
        }
    }
}

impl BehaviorNode for InverterNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        match self.child.tick(blackboard, dt) {
            NodeStatus::Success => NodeStatus::Failure,
            NodeStatus::Failure => NodeStatus::Success,
            NodeStatus::Running => NodeStatus::Running,
        }
    }

    fn reset(&mut self) {
        self.child.reset();
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Repeater node - repeats child N times or until failure
pub struct RepeaterNode {
    name: String,
    child: Box<dyn BehaviorNode>,
    count: usize,
    current: usize,
    repeat_on_failure: bool,
}

impl RepeaterNode {
    pub fn new(name: &str, child: Box<dyn BehaviorNode>, count: usize, repeat_on_failure: bool) -> Self {
        Self {
            name: name.to_string(),
            child,
            count,
            current: 0,
            repeat_on_failure,
        }
    }

    pub fn infinite(name: &str, child: Box<dyn BehaviorNode>) -> Self {
        Self::new(name, child, usize::MAX, true)
    }
}

impl BehaviorNode for RepeaterNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        if self.current >= self.count {
            return NodeStatus::Success;
        }

        let status = self.child.tick(blackboard, dt);

        match status {
            NodeStatus::Running => NodeStatus::Running,
            NodeStatus::Success => {
                self.current += 1;
                if self.current >= self.count {
                    self.current = 0;
                    NodeStatus::Success
                } else {
                    self.child.reset();
                    NodeStatus::Running
                }
            }
            NodeStatus::Failure => {
                if self.repeat_on_failure {
                    self.child.reset();
                    NodeStatus::Running
                } else {
                    self.current = 0;
                    NodeStatus::Failure
                }
            }
        }
    }

    fn reset(&mut self) {
        self.current = 0;
        self.child.reset();
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Conditional node - checks blackboard value
pub struct ConditionNode {
    name: String,
    condition: Box<dyn Fn(&Blackboard) -> bool + Send + Sync>,
}

impl ConditionNode {
    pub fn new<F>(name: &str, condition: F) -> Self
    where
        F: Fn(&Blackboard) -> bool + Send + Sync + 'static,
    {
        Self {
            name: name.to_string(),
            condition: Box::new(condition),
        }
    }
}

impl BehaviorNode for ConditionNode {
    fn tick(&mut self, blackboard: &mut Blackboard, _dt: f32) -> NodeStatus {
        if (self.condition)(blackboard) {
            NodeStatus::Success
        } else {
            NodeStatus::Failure
        }
    }

    fn reset(&mut self) {}

    fn name(&self) -> &str {
        &self.name
    }
}

/// Action node - performs an action
pub struct ActionNode {
    name: String,
    action: Box<dyn Fn(&mut Blackboard, f32) -> NodeStatus + Send + Sync>,
}

impl ActionNode {
    pub fn new<F>(name: &str, action: F) -> Self
    where
        F: Fn(&mut Blackboard, f32) -> NodeStatus + Send + Sync + 'static,
    {
        Self {
            name: name.to_string(),
            action: Box::new(action),
        }
    }
}

impl BehaviorNode for ActionNode {
    fn tick(&mut self, blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        (self.action)(blackboard, dt)
    }

    fn reset(&mut self) {}

    fn name(&self) -> &str {
        &self.name
    }
}

/// Wait node - waits for specified time
pub struct WaitNode {
    name: String,
    duration: f32,
    elapsed: f32,
}

impl WaitNode {
    pub fn new(name: &str, duration: f32) -> Self {
        Self {
            name: name.to_string(),
            duration,
            elapsed: 0.0,
        }
    }
}

impl BehaviorNode for WaitNode {
    fn tick(&mut self, _blackboard: &mut Blackboard, dt: f32) -> NodeStatus {
        self.elapsed += dt;
        if self.elapsed >= self.duration {
            self.elapsed = 0.0;
            NodeStatus::Success
        } else {
            NodeStatus::Running
        }
    }

    fn reset(&mut self) {
        self.elapsed = 0.0;
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Behavior tree root
pub struct BehaviorTree {
    root: Box<dyn BehaviorNode>,
    blackboard: Blackboard,
}

impl BehaviorTree {
    pub fn new(root: Box<dyn BehaviorNode>) -> Self {
        Self {
            root,
            blackboard: Blackboard::new(),
        }
    }

    pub fn tick(&mut self, dt: f32) -> NodeStatus {
        self.root.tick(&mut self.blackboard, dt)
    }

    pub fn reset(&mut self) {
        self.root.reset();
        self.blackboard.clear();
    }

    pub fn blackboard(&self) -> &Blackboard {
        &self.blackboard
    }

    pub fn blackboard_mut(&mut self) -> &mut Blackboard {
        &mut self.blackboard
    }
}

/// Behavior tree builder for easier construction
pub struct BehaviorTreeBuilder {
    nodes: Vec<Box<dyn BehaviorNode>>,
}

impl BehaviorTreeBuilder {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn sequence(mut self, name: &str, children: Vec<Box<dyn BehaviorNode>>) -> Self {
        let mut seq = SequenceNode::new(name);
        for child in children {
            seq.add_child(child);
        }
        self.nodes.push(Box::new(seq));
        self
    }

    pub fn selector(mut self, name: &str, children: Vec<Box<dyn BehaviorNode>>) -> Self {
        let mut sel = SelectorNode::new(name);
        for child in children {
            sel.add_child(child);
        }
        self.nodes.push(Box::new(sel));
        self
    }

    pub fn condition<F>(mut self, name: &str, condition: F) -> Self
    where
        F: Fn(&Blackboard) -> bool + Send + Sync + 'static,
    {
        self.nodes.push(Box::new(ConditionNode::new(name, condition)));
        self
    }

    pub fn action<F>(mut self, name: &str, action: F) -> Self
    where
        F: Fn(&mut Blackboard, f32) -> NodeStatus + Send + Sync + 'static,
    {
        self.nodes.push(Box::new(ActionNode::new(name, action)));
        self
    }

    pub fn wait(mut self, name: &str, duration: f32) -> Self {
        self.nodes.push(Box::new(WaitNode::new(name, duration)));
        self
    }

    pub fn build(self) -> BehaviorTree {
        if self.nodes.len() == 1 {
            BehaviorTree::new(self.nodes.into_iter().next().unwrap())
        } else {
            let mut seq = SequenceNode::new("Root");
            for node in self.nodes {
                seq.add_child(node);
            }
            BehaviorTree::new(Box::new(seq))
        }
    }
}